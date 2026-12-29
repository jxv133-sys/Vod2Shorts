"""Video Highlight Generator — Web Server

Serves a web UI at http://0.0.0.0:6800 that replaces the tkinter GUI.

Usage:
    python3 web_server.py [--uploads-dir DIR] [--output-dir DIR]

The server:
- Accepts video uploads (saved to uploads/)
- Runs the pipeline in background threads
- Streams progress via Server-Sent Events (SSE)
- Serves completed clips as static files for download
- Supports multiple concurrent jobs with a job queue
"""

from __future__ import annotations

import json
import logging
import math
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterator

# Ensure FFmpeg (Homebrew) is on PATH regardless of how the script is launched
_HOMEBREW_BIN = "/opt/homebrew/bin"
if _HOMEBREW_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _HOMEBREW_BIN + ":" + os.environ.get("PATH", "")

# Fix SSL certificate verification on macOS Python.org builds
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except ImportError:
    pass  # Never disable TLS verification; install certifi if downloads fail

from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from config import Config
from pipeline.audio_extractor import extract_audio
from pipeline.clip_extractor import extract_clips, generate_thumbnail
from pipeline.exceptions import PipelineError
from pipeline.facecam_relocator import FacecamRelocator
from pipeline.models import SessionStore, VerticalFormattingJob
from pipeline.report_generator import generate_report
from pipeline.scorer import score_segments
from pipeline.subtitle_generator import generate_subtitles
from pipeline.transcriber import transcribe
from pipeline import clip_eyes, gpu_turn, whisper_server
from pipeline.models import Clip, FacecamRegion, Transcript
from pipeline.clip_picker import Loudness, pick_clips, transcript_words
from pipeline.edit_plan import EditPlan, build_plan
from pipeline.edit_renderer import render_plan, render_with_fallback, video_size
from pipeline.shorts_formatter import make_vertical, vertical_output_path
from pipeline.subtitle_generator import clean_copy_path
import clip_text
from job_report import JobReport
import ready_export
import vod_cache
from channel_watch import ChannelWatch
from pipeline.game_finder import find_game
from settings_schema import DEFAULT_SETTINGS, validate_setting
from store import Store
from upload_queue import UploadQueue
from youtube import YouTube

# ---------------------------------------------------------------------------
# Directories
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).parent
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
WEB_DIR = BASE_DIR / "web"
# Job history, settings and the VOD cache (set with --data-dir)
DATA_DIR = BASE_DIR / "data"

UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# When True, uploaded source videos are deleted after the job finishes (done or failed).
# Can be disabled via --no-cleanup-uploads CLI flag.
CLEANUP_UPLOADS: bool = True

# Maximum number of pipeline jobs that run at the same time.  Whisper and
# FFmpeg already use every CPU core, so running jobs one at a time is faster
# overall and keeps each job's log stream separate.  Extra jobs wait in the
# QUEUED state.  Changed via --max-concurrent-jobs.
MAX_CONCURRENT_JOBS: int = 1
_job_slots = threading.BoundedSemaphore(MAX_CONCURRENT_JOBS)


# ---------------------------------------------------------------------------
# Job state
# ---------------------------------------------------------------------------

class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    # A Discord job whose clips were all deleted by the cleanup
    EXPIRED = "expired"


@dataclass
class Job:
    job_id: str
    video_path: str
    config: Config
    status: JobStatus = JobStatus.QUEUED
    log_lines: list[str] = field(default_factory=list)
    result_clips: list[dict] = field(default_factory=list)  # [{path, name, why_chosen}]
    error: str = ""
    created_at: float = field(default_factory=time.time)
    job_config_options: dict = field(default_factory=dict)
    # Where the job came from: "upload", "gui-url", "discord" or "channel"
    source: str = "upload"
    source_url: str = ""
    video_title: str = ""
    game: str = ""  # its hashtag goes on every clip
    # Latest progress event: {"stage", "total", "stage_name", "percentage"}
    progress: dict | None = None
    # Steps, moments and problems, for the web page
    report: JobReport = field(default_factory=JobReport)
    finished_at: float = 0.0
    discord_channel_id: str = ""
    discord_status_message_id: str = ""
    clips_posted: bool = False
    # Jobs started together from the web GUI share one
    batch_id: str = ""
    # The job's claim on the PC's GPU, with the idle_hands setting on
    pc_hold: gpu_turn.Hold | None = None
    # Cancellation signal — set this event to request cancellation
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # SSE subscribers: each is a queue.Queue that receives log-line strings
    _subscribers: list[queue.Queue] = field(default_factory=list)

    def add_log(self, line: str) -> None:
        self.log_lines.append(line)
        if line != "__DONE__":
            _save_log_line(self.job_id, line)
        for q in list(self._subscribers):
            try:
                q.put_nowait(line)
            except queue.Full:
                pass

    def add_progress(self, stage: int, total: int, stage_name: str = "", percentage: int = 0) -> None:
        """Emit a progress event to all SSE subscribers (not stored in log_lines).

        The latest event is also kept on ``self.progress`` so the bot can poll it.
        """
        self.progress = {"stage": stage, "total": total, "stage_name": stage_name,
                         "percentage": percentage}
        if self.report.step(stage):
            _persist(self)
        msg = json.dumps({
            "type": "progress",
            "stage": stage,
            "total": total,
            "stage_name": stage_name,
            "percentage": percentage
        })
        sentinel = f"__PROGRESS__:{msg}"
        for q in list(self._subscribers):
            try:
                q.put_nowait(sentinel)
            except queue.Full:
                pass

    def current_progress(self) -> dict | None:
        """``progress``, saying so while the job waits for the PC."""
        waiting = self.pc_hold.waiting() if self.pc_hold else ""
        if waiting and self.progress:
            return {**self.progress, "stage_name": waiting}
        return self.progress

    def step_fraction(self) -> float:
        """How much of the current step is done, 0 to 1. 0 when there's no telling."""
        what, done, total = self.report.doing
        if total:
            return min(1.0, done / total)
        if self.progress and self.progress["stage"] == 0:
            return self.progress["percentage"] / 100
        if self.progress and self.progress["stage"] == 2:
            return max(0.0, (self.progress["percentage"] - 10) / 50)    # it runs from 10 to 60
        return 0.0

    def release_pc(self) -> None:
        if self.pc_hold:
            self.pc_hold.release()
            self.pc_hold = None

    def add_llm_progress(self, current: int, total: int) -> None:
        """Emit an LLM scoring progress event to all SSE subscribers."""
        if current == total:
            msg = json.dumps({"type": "llm_done", "scored": total})
        else:
            msg = json.dumps({"type": "llm_progress", "current": current, "total": total})
        sentinel = f"__LLM_PROGRESS__:{msg}"
        for q in list(self._subscribers):
            try:
                q.put_nowait(sentinel)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=500)
        # Replay existing log lines so a late subscriber catches up
        for line in self.log_lines:
            try:
                q.put_nowait(line)
            except queue.Full:
                break
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        try:
            self._subscribers.remove(q)
        except ValueError:
            pass


# In-memory job registry (job_id -> Job)
_jobs: dict[str, Job] = {}
_jobs_lock = threading.Lock()

# In-memory session store for mini-editor
_session_store = SessionStore()

# In-memory detection cache for mini-editor
# Key: (clip_path, frame_width, frame_height, mtime)
# Value: dict with facecam_region data or None
_detection_cache: dict[tuple, dict | None] = {}
_detection_cache_lock = threading.Lock()

# In-memory preview cache for mini-editor
# Key: (clip_path, facecam_x, facecam_y, facecam_width, facecam_height, mtime)
# Value: preview image path
_preview_cache: dict[tuple, str] = {}
_preview_cache_lock = threading.Lock()

# In-memory store for VerticalFormattingJob objects
# Key: job_id (str)
# Value: VerticalFormattingJob
_formatting_jobs: dict[str, "VerticalFormattingJob"] = {}
_formatting_jobs_lock = threading.Lock()

# Queue for VerticalFormattingJob IDs waiting to be processed
_formatting_job_queue: queue.Queue = queue.Queue()


def _vertical_formatting_worker() -> None:
    """Background worker thread that processes queued VerticalFormattingJobs.

    Runs indefinitely as a daemon thread.  Picks job IDs from
    ``_formatting_job_queue``, looks them up in ``_formatting_jobs``, and
    calls ``process_vertical_formatting_job()`` from the vertical formatter.
    """
    from pipeline.vertical_formatter import process_vertical_formatting_job as _process_job

    _wlog = logging.getLogger(__name__)
    while True:
        try:
            job_id = _formatting_job_queue.get(timeout=5)
        except queue.Empty:
            continue

        try:
            with _formatting_jobs_lock:
                formatting_job = _formatting_jobs.get(job_id)

            if formatting_job is None:
                _wlog.warning("Vertical formatting worker: job %s not found", job_id)
                continue

            if formatting_job.status == "cancelled":
                _wlog.info("Vertical formatting worker: job %s already cancelled", job_id)
                continue

            _wlog.info("Vertical formatting worker: starting job %s", job_id)
            _process_job(formatting_job)
            _wlog.info(
                "Vertical formatting worker: finished job %s with status %s",
                job_id, formatting_job.status,
            )
        except Exception as exc:  # noqa: BLE001
            _wlog.exception("Vertical formatting worker: unexpected error for job %s: %s", job_id, exc)
        finally:
            _formatting_job_queue.task_done()


# Start the background vertical formatting worker thread
_vertical_formatting_thread = threading.Thread(
    target=_vertical_formatting_worker,
    daemon=True,
    name="vertical-formatting-worker",
)
_vertical_formatting_thread.start()


def _get_job(job_id: str) -> Job | None:
    with _jobs_lock:
        return _jobs.get(job_id)


def _register_job(job: Job) -> None:
    with _jobs_lock:
        _jobs[job.job_id] = job


# ---------------------------------------------------------------------------
# Persistence (job history survives restarts)
# ---------------------------------------------------------------------------

# The YouTube upload queue; None until init_store() runs, like the store
uploads = None
# The channel that's clipped by itself; None until then as well
channel = None

# None until init_store() runs (in main()); persistence is then a no-op, which
# keeps the server usable from tests and scripts that never set a data dir.
_store: Store | None = None

INTERRUPTED_ERROR = "Server restarted while this job was running"


def init_store(data_dir: Path) -> None:
    """Open (or create) the SQLite store in *data_dir*."""
    global _store, uploads, channel
    data_dir.mkdir(parents=True, exist_ok=True)
    _store = Store(str(data_dir / "vod2shorts.db"))
    uploads = UploadQueue(sys.modules[__name__], YouTube(str(data_dir / "youtube.json")))
    channel = ChannelWatch(sys.modules[__name__])


def _current_settings() -> dict:
    return _store.get_settings() if _store is not None else dict(DEFAULT_SETTINGS)


def _job_record(job: Job) -> dict:
    return {
        "id": job.job_id,
        "source": job.source,
        "source_url": job.source_url,
        "video_title": job.video_title,
        "game": job.game,
        "video_path": job.video_path,
        "status": str(job.status.value if isinstance(job.status, JobStatus) else job.status),
        "error": job.error,
        "created_at": job.created_at,
        "finished_at": job.finished_at,
        "output_dir": job.config.output_dir,
        "config_options": job.job_config_options,
        "discord_channel_id": job.discord_channel_id,
        "discord_status_message_id": job.discord_status_message_id,
        "clips_posted": job.clips_posted,
        "batch_id": job.batch_id,
        "report": job.report.to_dict(),
    }


def _job_file(folder: str, job_id: str, suffix: str) -> Path:
    """A job's own file in the data folder: its log or its picture."""
    return DATA_DIR / folder / f"{Path(job_id).name}{suffix}"


def _save_log_line(job_id: str, line: str) -> None:
    """Keep the log for after a restart (no-op without a store)."""
    if _store is None:
        return
    try:
        path = _job_file("logs", job_id, ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass    # a full disk is no reason to stop the job


def saved_log(job_id: str) -> list[str]:
    try:
        return _job_file("logs", job_id, ".txt").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _save_cover(job: Job) -> None:
    """A picture of the video for the job's card. Without one the card stays plain."""
    if _store is None:
        return
    frame = clip_eyes.grab_frame(job.video_path, job.report.length * 0.2)
    if frame:
        try:
            path = _job_file("covers", job.job_id, ".jpg")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(frame)
        except OSError:
            pass


# Snapshot and write happen under one lock, so a save that read the clips
# before a change can never be written after the save that includes it.
_persist_lock = threading.Lock()


def _persist(job: Job) -> None:
    """Save the job and its clips (no-op without a store)."""
    if _store is None:
        return
    try:
        with _persist_lock:
            if _get_job(job.job_id) is not job:
                return  # removed from the list meanwhile
            _store.save_job(_job_record(job))
            _store.save_clips(job.job_id, list(job.result_clips))
    except Exception:  # noqa: BLE001 — never let a disk hiccup kill a job
        logging.getLogger(__name__).exception("Failed to save job %s", job.job_id)


def _load_jobs_from_store() -> None:
    """Register every saved job. Jobs that were queued or running when the
    server stopped are marked failed; interrupted vertical renders re-queue."""
    if _store is None:
        return
    for rec in _store.load_jobs():
        if _get_job(rec["id"]) is not None:
            continue
        cfg = Config(work_dir=tempfile.gettempdir(), output_dir=rec.get("output_dir") or str(OUTPUT_DIR))
        options = rec.get("config_options") or {}
        cfg.subtitle_style = options.get("subtitle_style", cfg.subtitle_style)
        cfg.sfx_dir = str(DATA_DIR / "sfx")
        job = Job(job_id=rec["id"], video_path=rec.get("video_path") or "", config=cfg)
        try:
            job.status = JobStatus(rec.get("status") or "failed")
        except ValueError:
            job.status = JobStatus.FAILED
        job.error = rec.get("error") or ""
        job.created_at = rec.get("created_at") or job.created_at
        job.finished_at = rec.get("finished_at") or 0.0
        job.job_config_options = options
        job.source = rec.get("source") or "upload"
        job.source_url = rec.get("source_url") or ""
        job.video_title = rec.get("video_title") or ""
        job.game = rec.get("game") or ""
        job.discord_channel_id = rec.get("discord_channel_id") or ""
        job.discord_status_message_id = rec.get("discord_status_message_id") or ""
        job.clips_posted = bool(rec.get("clips_posted"))
        job.batch_id = rec.get("batch_id") or ""
        job.report = JobReport(rec.get("report"))
        for clip in rec.get("clips", []):
            clip["why_chosen"] = ""
            report = clip.get("report_path")
            if report and os.path.exists(report):
                try:
                    with open(report, encoding="utf-8") as fh:
                        clip["why_chosen"] = fh.read()
                except OSError:
                    pass
            job.result_clips.append(clip)
        interrupted = job.status in (JobStatus.QUEUED, JobStatus.RUNNING)
        if interrupted:
            job.status = JobStatus.FAILED
            job.error = INTERRUPTED_ERROR
            job.finished_at = job.finished_at or time.time()
            if job.report.steps and not job.report.steps[-1]["end"]:
                # Nobody knows when it stopped; the time the server was off doesn't count
                job.report.steps[-1]["end"] = job.report.steps[-1]["start"]
        _register_job(job)
        if interrupted:
            _persist(job)
        for clip in job.result_clips:
            if clip.get("vertical_status") in ("queued", "running"):
                clip["vertical_status"] = "none"
                _queue_vertical(job, clip)


# ---------------------------------------------------------------------------
# Clips: lookup, review rules, files
# ---------------------------------------------------------------------------

REVIEW_STATES = ("unreviewed", "kept", "discarded")
DISCARD_GRACE_SECONDS = 3600.0
_review_lock = threading.Lock()


def _all_jobs() -> list[Job]:
    with _jobs_lock:
        return list(_jobs.values())


def forget_job(job_id: str) -> None:
    """Drop a job from the list and the store. Its files aren't touched."""
    with _jobs_lock:
        _jobs.pop(job_id, None)
    if _store is not None:
        with _persist_lock:
            _store.delete_job(job_id)
        for path in (_job_file("logs", job_id, ".txt"), _job_file("covers", job_id, ".jpg")):
            path.unlink(missing_ok=True)


def _find_clip(clip_id: str) -> tuple[Job, dict] | None:
    for job in _all_jobs():
        for clip in job.result_clips:
            if clip.get("clip_id") == clip_id:
                return job, clip
    return None


def _find_clip_by_message(message_id: str) -> tuple[Job, dict] | None:
    if not message_id:
        return None
    for job in _all_jobs():
        for clip in job.result_clips:
            if clip.get("discord_message_id") == message_id:
                return job, clip
    return None


def _mark_for_discord(clip: dict) -> None:
    """Ask the bot to bring a clip's Discord message up to date (it polls)."""
    if clip.get("discord_message_id"):
        clip["discord_sync"] = uuid.uuid4().hex


def set_clip_text(clip_id: str, changes: dict) -> tuple[Job, dict]:
    """Change a clip's title, description or hashtags.

    Raises:
        ValueError: an unknown field, or an empty title.
        KeyError: no clip with that id.
    """
    cleaned = clip_text.clean_changes(changes)
    found = _find_clip(clip_id)
    if found is None:
        raise KeyError(clip_id)
    job, clip = found
    with _review_lock:
        clip.update(cleaned)
        _mark_for_discord(clip)
    _persist(job)
    return job, clip


def set_vod_game(clip_id: str, game: str) -> Job:
    """Set the game of a clip's VOD, and swap its hashtag on every clip that
    isn't on YouTube yet. An empty *game* takes the hashtag off.

    Raises:
        ValueError: a name no hashtag can be made of.
        KeyError: no clip with that id.
    """
    game = clip_text.clean_title(game)[:60].strip()
    if game and not clip_text.game_tag(game):
        raise ValueError("A game's name needs letters or numbers")
    found = _find_clip(clip_id)
    if found is None:
        raise KeyError(clip_id)
    job = found[0]
    with _review_lock:
        old, job.game = job.game, game
        for clip in job.result_clips:
            if clip.get("uploaded_at") or clip.get("upload_status") in ("uploading", "done"):
                continue
            clip["hashtags"] = clip_text.with_game(clip.get("hashtags"), game, old)
            _mark_for_discord(clip)
    _persist(job)
    return job


def remake_short(clip_id: str, facecam=None, set_facecam: bool = False) -> dict:
    """Queue a clip's Short to be rendered again.

    With ``set_facecam``, *facecam* replaces the automatic detection: a dict of
    fractions of the frame (x, y, width, height), or None for no facecam.

    Raises:
        KeyError: no clip with that id.
        ValueError: it is being made right now.
    """
    found = _find_clip(clip_id)
    if found is None:
        raise KeyError(clip_id)
    job, clip = found
    with _review_lock:
        if clip.get("vertical_status") in ("queued", "running"):
            raise ValueError("That Short is already being made")
        if clip.get("upload_status") == "uploading":
            raise ValueError("That Short is being uploaded right now")
        if set_facecam:
            clip["facecam"] = facecam
        clip["vertical_status"] = "queued"
    _persist(job)
    _queue_vertical(job, clip)
    return clip


def set_clip_review(clip_id: str, review: str, now: float, by: str = "discord") -> dict:
    """Apply a review to a clip and return the clip.

    kept: clears any pending discard and queues the Short if it's missing (it
    failed, or the clip was made by an older version). discarded: files are
    deleted by the maintenance loop an hour later unless the clip is kept
    again first. unreviewed: back to neutral. ``by`` is "discord" or "gui"; a
    review made in the GUI isn't undone by re-reading old Discord reactions.

    Raises:
        ValueError: unknown review state.
        KeyError: no clip with that id.
    """
    if review not in REVIEW_STATES:
        raise ValueError(f"review must be one of {', '.join(REVIEW_STATES)}")
    found = _find_clip(clip_id)
    if found is None:
        raise KeyError(clip_id)
    job, clip = found
    queue_vertical = False
    with _review_lock:
        clip["review"] = review
        clip["reviewed_at"] = now
        clip["reviewed_by"] = by
        if by == "gui":
            _mark_for_discord(clip)
        if review == "discarded":
            clip["discard_after"] = now + DISCARD_GRACE_SECONDS
        else:
            clip["discard_after"] = 0.0
        if review != "kept" and clip.get("upload_status") == "queued":
            clip["upload_status"] = ""
        if (review == "kept"
                and clip.get("vertical_status", "none") in ("none", "failed")):
            clip["vertical_status"] = "queued"
            queue_vertical = True
    _persist(job)
    if queue_vertical:
        _queue_vertical(job, clip)
    return clip


CLIP_FILE_SUFFIXES = (".mp4", ".srt", "_why_chosen.txt", "_thumb.jpg", "_preview.mp4",
                      "_clean.mp4", "_vertical.mp4", "_vertical_thumb.jpg")


def _delete_clip_files(clip: dict) -> tuple[list[str], list[str]]:
    """Delete a clip and every file made from it. Returns (deleted, errors)."""
    base = os.path.splitext(clip["path"])[0]
    deleted: list[str] = []
    errors: list[str] = []
    paths = [base + suffix for suffix in CLIP_FILE_SUFFIXES]
    if clip.get("vertical_path") and clip["vertical_path"] not in paths:
        paths.append(clip["vertical_path"])
    for path in paths:
        if os.path.exists(path):
            try:
                os.remove(path)
                deleted.append(path)
            except OSError as exc:
                errors.append(f"Failed to delete {path}: {exc}")
    return deleted, errors


def delete_unkept(job: Job) -> int:
    """Delete a finished job's clips that were neither kept nor put on YouTube, and the
    job itself once it has none left. The downloaded video stays. Returns how many went."""
    with _review_lock:
        gone = [c for c in job.result_clips if c.get("review") != "kept" and not c.get("uploaded_at")
                and not c.get("upload_status") and c.get("vertical_status") not in ("queued", "running")]
        for clip in gone:
            _delete_clip_files(clip)
        job.result_clips[:] = [c for c in job.result_clips if c not in gone]
    if job.result_clips:
        _persist(job)
    elif gone:
        forget_job(job.job_id)
    return len(gone)


# ---------------------------------------------------------------------------
# Vertical versions made when a clip is kept (one at a time)
# ---------------------------------------------------------------------------

_vertical_queue: queue.Queue = queue.Queue()
_vertical_worker_started = False
_vertical_worker_lock = threading.Lock()


def _queue_vertical(job: Job, clip: dict) -> None:
    global _vertical_worker_started
    clip["vertical_status"] = "queued"
    with _vertical_worker_lock:
        if not _vertical_worker_started:
            threading.Thread(target=_vertical_worker, daemon=True, name="keep-vertical-worker").start()
            _vertical_worker_started = True
    _vertical_queue.put((job, clip))


def _vertical_worker() -> None:
    while True:
        job, clip = _vertical_queue.get()
        try:
            _render_vertical(job, clip)
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception("Vertical render crashed for %s", clip.get("clip_id"))
            clip["vertical_status"] = "failed"
        finally:
            _mark_for_discord(clip)
            _persist(job)
            _vertical_queue.task_done()


def _edit_short(job: Job, clip, words, loudness, clip_path: str) -> dict:
    """Render a clip's finished Short; returns the fields to store on the clip."""
    out = vertical_output_path(clip_path)
    try:
        plan = render_with_fallback(clip, words, loudness, job.video_path, out, job.config,
                                    detect_from=clip_path)
    except PipelineError as exc:
        # Keep the clip: the original is fine and the Short can be retried
        job.add_log(f"[Editor] Clip #{clip.rank} couldn't be edited: {exc}")
        return {"vertical_status": "failed", "vertical_path": None, "short_error": str(exc)[:300],
                "edit_plan": build_plan(clip, words, loudness, "off").to_dict()}
    return {"vertical_status": "done", "vertical_path": out, "short_error": "",
            "short_made_at": time.time(),
            "short_duration": round(plan.duration, 2), "edit_plan": plan.to_dict()}


def _render_saved_plan(job: Job, clip: dict) -> None:
    """Make a Short again, from the VOD or else from the original clip."""
    out = vertical_output_path(clip["path"])
    from_vod = bool(job.video_path) and os.path.exists(job.video_path)
    source = job.video_path if from_vod else clip["path"]
    plan = EditPlan.from_dict(clip["edit_plan"])
    try:
        chosen = ({"region": _facecam_region(clip["facecam"], source)} if "facecam" in clip
                  else {"detect_from": clip["path"]})
        render_plan(plan, source, out, job.config,
                    offset=0.0 if from_vod else float(clip.get("start", 0.0)), **chosen)
        clip.update(vertical_status="done", vertical_path=out, short_error="",
                    short_duration=round(plan.duration, 2), short_made_at=time.time())
    except PipelineError as exc:
        # An earlier Short is still on disk when only the new one failed
        had_one = bool(clip.get("vertical_path")) and os.path.exists(clip["vertical_path"])
        clip.update(vertical_status="done" if had_one else "failed", short_error=str(exc)[:300])
    _mark_for_discord(clip)
    _persist(job)


def _saved_transcript(job: Job) -> Transcript | None:
    path = Path(job.config.output_dir) / "transcript.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return Transcript.from_dict(json.load(fh))
    except (OSError, ValueError, KeyError) as exc:
        logging.getLogger(__name__).warning("Couldn't read %s: %s", path, exc)
        return None


def _plain_plan(job: Job, clip: dict) -> dict:
    """A captions-only plan for a clip made before edit plans were saved."""
    transcript = _saved_transcript(job)
    words = transcript_words(transcript) if transcript else []
    cut = Clip(start=float(clip.get("start") or 0), end=float(clip.get("end") or 0),
               score=0.0, rank=int(clip.get("rank") or 0), segment_indices=[])
    return build_plan(cut, words, Loudness([]), "off").to_dict()


def _facecam_region(fractions: dict | None, path: str) -> FacecamRegion | None:
    """Fractions of the frame as pixels of the video at *path*."""
    if not fractions:
        return None
    w, h = video_size(path)
    x, y = round(fractions["x"] * w), round(fractions["y"] * h)
    corner = (("top" if fractions["y"] + fractions["height"] / 2 < 0.5 else "bottom") + "-"
              + ("left" if fractions["x"] + fractions["width"] / 2 < 0.5 else "right"))
    return FacecamRegion(x, y, max(2, min(w - x, round(fractions["width"] * w))),
                         max(2, min(h - y, round(fractions["height"] * h))), corner, 1.0)


def _render_vertical(job: Job, clip: dict) -> None:
    _log = logging.getLogger(__name__)
    if not os.path.exists(clip["path"]):
        clip["vertical_status"] = "failed"
        _persist(job)
        return
    clip["vertical_status"] = "running"
    _persist(job)
    if "facecam" in clip and not clip.get("edit_plan"):
        clip["edit_plan"] = _plain_plan(job, clip)
    if clip.get("edit_plan"):
        _render_saved_plan(job, clip)
        return
    clean = clean_copy_path(clip["path"])
    source = clean if os.path.exists(clean) else clip["path"]
    transcript = _saved_transcript(job)
    cfg = Config(work_dir=tempfile.gettempdir(), output_dir=job.config.output_dir)
    cfg.subtitle_style = job.job_config_options.get("subtitle_style", cfg.subtitle_style)
    try:
        out = make_vertical(source, vertical_output_path(clip["path"]), cfg, transcript,
                            float(clip.get("start", 0.0)), float(clip.get("end", 0.0)))
    except PipelineError as exc:
        _log.warning("Vertical version failed for %s: %s", clip["path"], exc)
        clip["vertical_status"] = "failed"
        _persist(job)
        return
    clip["vertical_path"] = out
    clip["vertical_status"] = "done"
    if source == clean:
        try:
            os.remove(clean)
        except OSError:
            pass
    _persist(job)


# ---------------------------------------------------------------------------
# Maintenance: discards after the grace period, expiry, VOD cache
# ---------------------------------------------------------------------------

MAINTENANCE_INTERVAL_SECONDS = 600


def maintenance_tick(now: float) -> dict:
    """Delete what's due and return counts of what went.

    1. Discarded clips whose grace period has passed.
    2. Unreviewed clips of Discord jobs ``cache_days`` after the job finished
       (GUI jobs never expire; kept clips never go). A Discord job left with
       no clips becomes EXPIRED and its folder is removed.
    3. Cached VODs ``cache_days`` after download that no queued/running job uses.
    """
    counts = {"discarded": 0, "expired": 0, "vod_cache": 0}
    cache_days = int(_current_settings().get("cache_days", 10))
    expiry_seconds = cache_days * 86400
    jobs = _all_jobs()
    _log = logging.getLogger(__name__)

    for job in jobs:
        expired_job = (job.source == "discord" and job.status == JobStatus.DONE
                       and job.finished_at and job.finished_at + expiry_seconds <= now)
        keep: list[dict] = []
        changed = False
        with _review_lock:
            for clip in job.result_clips:
                review = clip.get("review", "unreviewed")
                due_discard = (review == "discarded" and clip.get("discard_after")
                               and clip["discard_after"] <= now)
                due_expiry = expired_job and review == "unreviewed"
                if due_discard or due_expiry:
                    _delete_clip_files(clip)
                    counts["discarded" if due_discard else "expired"] += 1
                    changed = True
                else:
                    keep.append(clip)
            if changed:
                job.result_clips[:] = keep
        if not changed:
            continue
        if job.source == "discord" and not keep and job.status == JobStatus.DONE:
            job.status = JobStatus.EXPIRED
            out_dir = job.config.output_dir
            try:
                transcript_json = os.path.join(out_dir, "transcript.json")
                if os.path.exists(transcript_json):
                    os.remove(transcript_json)
                os.rmdir(out_dir)
            except OSError:
                pass  # folder still holds other files; leave it
        _persist(job)

    if _store is not None:
        in_use = {j.video_path for j in jobs if j.status in (JobStatus.QUEUED, JobStatus.RUNNING)}
        for entry in vod_cache.expired_entries(_store.cache_list(), now, cache_days, in_use):
            try:
                if os.path.exists(entry["path"]):
                    os.remove(entry["path"])
            except OSError as exc:
                _log.warning("Couldn't delete cached VOD %s: %s", entry["path"], exc)
                continue
            _store.cache_delete(entry["key"])
            counts["vod_cache"] += 1

    if any(counts.values()):
        _log.info("[Maintenance] Removed %s", counts)
    return counts


def _maintenance_loop() -> None:
    while True:
        try:
            maintenance_tick(time.time())
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).exception("Maintenance pass failed")
        time.sleep(MAINTENANCE_INTERVAL_SECONDS)


# ---------------------------------------------------------------------------
# Logging handler — forwards pipeline log records to the active job's SSE stream
# ---------------------------------------------------------------------------

class JobLogHandler(logging.Handler):
    """A logging.Handler that forwards pipeline log records to a Job's add_log()."""

    def __init__(self, job: Job) -> None:
        super().__init__()
        self._job = job

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self._job.add_log(msg)
        except Exception:
            self.handleError(record)


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def _get_video_duration(video_path: str) -> float:
    import subprocess
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 86400.0


class _CancelledError(Exception):
    """Raised internally when a job's cancel_event is set."""


def _is_next(job: Job) -> bool:
    """Whether no job that was added earlier is still waiting for a slot."""
    for other in _all_jobs():  # oldest first
        if other is job:
            return True
        if other.status == JobStatus.QUEUED and not other.cancel_event.is_set():
            return False
    return True


def _run_pipeline_for_job(job: Job) -> None:
    """Wait for a free job slot, then run the pipeline for *job*.

    Jobs stay QUEUED until a slot frees up.  A job cancelled while it waits
    never takes a slot: ``_execute_pipeline`` sees the cancel event at its
    first checkpoint and finishes the job as CANCELLED.
    """
    slots = _job_slots
    acquired = _is_next(job) and slots.acquire(blocking=False)
    if not acquired:
        job.add_log(f"[Job {job.job_id[:8]}] Queued — waiting for an earlier job to finish")
        while not job.cancel_event.is_set():
            if not _is_next(job):
                time.sleep(0.2)
            elif slots.acquire(timeout=0.5):
                acquired = True
                break
    try:
        _execute_pipeline(job)
    finally:
        if acquired:
            slots.release()


def _clip_title(clip, scored_segments) -> str:
    """The LLM title of the clip's best-scoring segment ("" without the LLM).

    The judge's title for the finished cut wins when there is one.
    """
    if clip.judgement and clip.judgement.title:
        return clip.judgement.title
    candidates = [scored_segments[i] for i in clip.segment_indices
                  if 0 <= i < len(scored_segments)]
    if not candidates:
        return ""
    seed = max(candidates, key=lambda s: s.clip_score)
    meta = getattr(seed, "llm_metadata", None)
    return (meta.title or "") if meta else ""


def _title_folder_name(title: str, job_id: str) -> str:
    """Job folder name for link jobs: '<safe title>_<short job id>'."""
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:60]
    return f"{safe or 'video'}_{job_id[:8]}"


def _download_stage(job: Job, total_stages: int) -> None:
    """Download a link job's video and point the job at it.

    Every link job goes through the VOD cache (kept for cache_days). Discord
    takes YouTube and Twitch only; the GUI takes any site yt-dlp can read.
    """
    reached = 0

    def progress(pct: int) -> None:
        nonlocal reached
        reached = pct
        job.add_progress(0, total_stages, "Downloading", pct)

    def on_retry(reason: str, seconds: float) -> None:
        wait = f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.0f} min"
        job.add_log(f"[Download] {reason}")
        job.add_log(f"[Download] Trying again in {wait}")
        job.add_progress(0, total_stages, f"Download failed, trying again in {wait}", reached)

    quality = int(job.job_config_options.get("download_quality") or 720)
    cookies = os.environ.get("YTDLP_COOKIES_FILE") or None
    progress(0)
    job.add_log(f"[Download] {job.source_url} (max {quality}p)")
    t0 = time.time()
    if _store is None:
        raise PipelineError("The server has no data store; start it with --data-dir")
    path, title = vod_cache.fetch_vod(
        job.source_url, str(DATA_DIR / "vod_cache"), _store, quality,
        progress_callback=progress, cancel_event=job.cancel_event, cookies_file=cookies,
        any_site=job.source != "discord", on_retry=on_retry)
    _use_video(job, path, title)
    job.add_log(f"[Download] Done in {time.time() - t0:.1f}s — {title}")
    job.add_log(f"[Job {job.job_id[:8]}] Output dir: {job.config.output_dir}")
    _persist(job)


def _use_video(job: Job, path: str, title: str) -> None:
    """Point *job* at its source video and give it a folder named after *title*."""
    job.video_path = path
    job.video_title = title
    base_output = job.job_config_options.get("output_dir") or str(OUTPUT_DIR)
    job.config.output_dir = os.path.join(base_output, _title_folder_name(title, job.job_id))
    job.job_config_options["original_video_path"] = path


def _apply_llm_weights(cfg: Config) -> None:
    """Scoring weights used whenever the LLM is on (same as the GUI form)."""
    cfg.llm_weight = 0.4
    cfg.text_weight = 0.35
    cfg.audio_weight = 0.25


# Per-job options of the GUI that aren't saved settings: name → (Config field, type)
EXTRA_OPTIONS: dict[str, tuple[str, type]] = {
    "keywords": ("keywords", list),
    "genre": ("genre", str),
    "platform": ("platform", str),
    "burn_subtitles": ("burn_subtitles", bool),
    "trim_silence": ("trim_silence", bool),
    "subtitle_style": ("subtitle_style", str),
    "text_weight": ("text_weight", float),
    "audio_weight": ("audio_weight", float),
    "reaction_weight": ("reaction_weight", float),
    "min_clip_duration": ("min_clip_duration", float),
    "max_clip_duration": ("max_clip_duration", float),
    "llm_audio_spike_percentage": ("llm_audio_spike_percentage", float),
    "llm_audio_gate": ("llm_audio_gate", bool),
    "repetition_penalty_threshold": ("repetition_penalty_threshold", float),
    "repetition_penalty_multiplier": ("repetition_penalty_multiplier", float),
}


def _clean_extras(raw: dict) -> dict:
    """Known extra options, converted to their types; empty values are left out.

    Raises:
        ValueError: a value of the wrong type, or impossible clip lengths.
    """
    out: dict = {}
    for name, (_field, kind) in EXTRA_OPTIONS.items():
        value = raw.get(name)
        if value is None or value == "":
            continue
        if kind is list:
            parts = value if isinstance(value, list) else str(value).split(",")
            value = [str(p).strip() for p in parts if str(p).strip()]
            if not value:
                continue
        elif kind is bool:
            value = value if isinstance(value, bool) else \
                str(value).strip().lower() not in ("false", "0", "no", "off")
        elif kind is float:
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be a number") from None
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} can't be negative")
        else:
            value = str(value).strip()
        out[name] = value
    low, high = out.get("min_clip_duration"), out.get("max_clip_duration")
    if (low if low is not None else 15.0) >= (high if high is not None else 45.0):
        raise ValueError("The shortest clip length must be below the longest")
    return out


def _create_url_job(url: str, source: str, options: dict, discord_channel_id: str = "",
                    video_path: str = "", video_title: str = "", extras: dict | None = None,
                    batch_id: str = "", output_dir: str = "") -> Job:
    """Create and start a job using the saved settings.

    ``options`` overrides settings for this job (keys from settings_schema) and
    ``extras`` holds the GUI's other options (see EXTRA_OPTIONS). With
    ``video_path`` (an upload or an already-downloaded VOD) nothing is
    downloaded.

    Raises:
        PipelineError: the LLM is on but its model isn't available.
    """
    settings = {**_current_settings(), **options}
    extras = dict(extras or {})
    base_output = output_dir or str(OUTPUT_DIR)
    job_id = str(uuid.uuid4())
    cfg = Config(work_dir=tempfile.mkdtemp(prefix="highlight_web_"))
    cfg.output_dir = base_output  # replaced by the job folder once the title is known
    cfg.whisper_model = settings["whisper_model"]
    cfg.top_n_clips = int(settings["top_n"])
    cfg.language = settings["language"]
    cfg.llm_enabled = bool(settings["llm_enabled"])
    cfg.llm_model = settings["llm_model"]
    cfg.vision_model = settings["vision_model"]
    cfg.whisper_on_pc = bool(settings["whisper_on_pc"])
    cfg.idle_hands = bool(settings["idle_hands"]) or cfg.whisper_on_pc
    # The picker already cuts tightly, and the Short carries the captions; the
    # original stays clean for anyone who wants to edit it by hand.
    cfg.trim_silence = False
    cfg.burn_subtitles = False
    cfg.edit_style = settings["edit_style"]
    cfg.sfx_dir = str(DATA_DIR / "sfx")
    for name, value in extras.items():
        setattr(cfg, EXTRA_OPTIONS[name][0], value)
    if "max_clip_duration" in extras:
        # The LLM may stretch a cut by a third, up to a minute
        cfg.clip_hard_max = max(cfg.max_clip_duration, min(60.0, cfg.max_clip_duration * 4 / 3))
    if cfg.llm_enabled:
        _apply_llm_weights(cfg)
        from pipeline.scorer import _check_llm_model_available
        if not _check_llm_model_available(cfg):
            shutil.rmtree(cfg.work_dir, ignore_errors=True)
            raise PipelineError(
                f"LLM model '{cfg.llm_model}' isn't available at {cfg.llm_endpoint} "
                f"(set OLLAMA_HOST). On the Ollama server run: ollama pull {cfg.llm_model}")

    if cfg.idle_hands and (cfg.whisper_url or cfg.whisper_on_pc or (
            cfg.llm_enabled and not gpu_turn.queued(cfg.llm_endpoint))) and gpu_turn.missing_settings():
        shutil.rmtree(cfg.work_dir, ignore_errors=True)
        raise PipelineError(gpu_turn.missing_settings())

    # With Idle Hands the Whisper server may only run during a turn
    if cfg.whisper_url and not cfg.idle_hands and not whisper_server.reachable(cfg.whisper_url):
        shutil.rmtree(cfg.work_dir, ignore_errors=True)
        raise PipelineError(whisper_server.unreachable_message(cfg.whisper_url))

    job = Job(job_id=job_id, video_path="", config=cfg)
    job.source = source
    job.source_url = url
    job.discord_channel_id = discord_channel_id
    job.batch_id = batch_id
    job.job_config_options = {
        "whisper_model": cfg.whisper_model, "top_n": cfg.top_n_clips,
        "llm_enabled": cfg.llm_enabled, "llm_model": cfg.llm_model,
        "language": cfg.language, "download_quality": int(settings["download_quality"]),
        "edit_style": cfg.edit_style, "subtitle_style": cfg.subtitle_style,
        "output_dir": base_output, "youtube_url": url, "extras": extras,
        # Only what was chosen for this job, so a retry follows newer settings
        "overrides": dict(options),
    }
    if video_path and source == "upload":
        job.video_path = video_path
        cfg.output_dir = os.path.join(base_output, _job_folder_name(video_path, job_id))
        job.job_config_options["original_video_path"] = video_path
    elif video_path:
        _use_video(job, video_path, video_title or Path(video_path).stem)
    _register_job(job)
    _persist(job)
    threading.Thread(target=_run_pipeline_for_job, args=(job,), daemon=True).start()
    return job


def _claim_pc(job: Job, model: str = "") -> None:
    """Ask for the PC's GPU until ``job.release_pc()``, with idle_hands on.

    *model* is the Ollama model the turn is for. Leave it out to transcribe:
    naming it lets it stay loaded, in memory Whisper needs.
    """
    if job.config.idle_hands and job.pc_hold is None:
        job.pc_hold = gpu_turn.pc.hold(model, job.cancel_event.is_set, job.add_log)


def _claim_llm(job: Job) -> None:
    """Get ready for LLM calls. Never holds the PC while Idle Hands queues them itself."""
    job.release_pc()
    if gpu_turn.queued(job.config.llm_endpoint):
        job.pc_hold = gpu_turn.hold_ollama(job.cancel_event.is_set, job.add_log)
    else:
        _claim_pc(job, job.config.llm_model)


def _execute_pipeline(job: Job) -> None:
    """Execute the full pipeline for a job, posting log lines to job.add_log()."""

    def log(text: str) -> None:
        job.add_log(text)

    job.status = JobStatus.RUNNING
    _persist(job)
    log(f"[Job {job.job_id[:8]}] Starting pipeline")
    log(f"[Job {job.job_id[:8]}] Input: {job.video_path}")
    log(f"[Job {job.job_id[:8]}] Output dir: {job.config.output_dir}")

    # Attach a logging handler so pipeline module log records stream to this job
    handler = JobLogHandler(job)
    handler.setFormatter(logging.Formatter("%(name)s %(levelname)s %(message)s"))
    pipeline_logger = logging.getLogger("pipeline")
    pipeline_logger.setLevel(logging.INFO)
    pipeline_logger.addHandler(handler)

    # Determine total stages (7 stages, no shorts)
    total_stages = 7

    try:
        # Stage 0: download the video for link jobs (YouTube/Twitch)
        if job.source_url and not job.video_path:
            if job.cancel_event.is_set():
                raise _CancelledError()
            _download_stage(job, total_stages)

        # Stage 1: Audio extraction (0% → 5%)
        if job.cancel_event.is_set():
            raise _CancelledError()
        job.add_progress(1, total_stages, "Audio Extraction", 5)
        log("[AudioExtractor] Starting...")
        t0 = time.time()
        wav_path = extract_audio(job.config, job.video_path)
        log(f"[AudioExtractor] Done in {time.time() - t0:.1f}s")
        video_duration = _get_video_duration(job.video_path)
        if video_duration < 86400.0:    # what it says when it can't tell
            job.report.length = video_duration
        _save_cover(job)

        # Stage 2: Transcription (5% → 60%)
        if job.cancel_event.is_set():
            raise _CancelledError()
        job.add_progress(2, total_stages, "Transcription", 10)
        log("[Transcriber] Starting...")
        if job.config.whisper_url or job.config.whisper_on_pc:
            _claim_pc(job)
        t0 = time.time()
        
        # Define progress callback for transcription
        def transcription_progress(percentage: int) -> None:
            if job.cancel_event.is_set():
                raise _CancelledError()
            job.add_progress(2, total_stages, "Transcription", percentage)
        
        transcript = transcribe(job.config, wav_path, progress_callback=transcription_progress)
        log(f"[Transcriber] Done in {time.time() - t0:.1f}s — {len(transcript.segments)} segment(s)")
        job.add_progress(2, total_stages, "Transcription", 60)

        if not transcript.segments:
            log("[Transcriber] Warning: No speech detected — scoring on audio energy only")
            job.report.note("No speech was found, so clips were picked by loudness alone.")

        # Stage 3: Scoring (60% → 70%)
        if job.cancel_event.is_set():
            raise _CancelledError()
        job.add_progress(3, total_stages, "Scoring Segments", 65)
        log("[Scorer] Starting...")
        if job.config.llm_enabled:
            _claim_llm(job)
        else:
            job.release_pc()
        t0 = time.time()
        wanted_llm = job.config.llm_enabled

        def llm_progress_callback(current: int, total: int) -> None:
            job.add_llm_progress(current, total)
            job.report.progress("score" if job.progress["stage"] == 3 else "judge", current, total)

        scored_segments = score_segments(job.config, transcript, wav_path,
                                         llm_progress_callback=llm_progress_callback)
        log(f"[Scorer] Done in {time.time() - t0:.1f}s — {len(scored_segments)} segment(s) scored")
        if wanted_llm and not job.config.llm_enabled:    # the scorer turns it off when it's missing
            job.report.note(f"{job.config.llm_model} wasn't available on the Ollama server, "
                            "so clips were picked without the LLM.")
        job.add_progress(3, total_stages, "Scoring Segments", 70)

        if not scored_segments:
            raise PipelineError("No segments to score. The video may have no audio content.")

        # Stage 4: Clip selection (70% → 75%)
        if job.cancel_event.is_set():
            raise _CancelledError()
        job.add_progress(4, total_stages, "Selecting Clips", 72)
        log("[ClipSelector] Starting...")
        t0 = time.time()
        if not job.game:
            known = sorted({j.game for j in _all_jobs() if j.game})
            job.game = find_game(job.config, job.video_title, known)
        log(f"[ClipSelector] Game: {job.game or 'not named in the title'}")
        job.job_config_options["video_duration"] = video_duration
        clips = pick_clips(job.config, scored_segments, transcript, video_duration, wav_path,
                           progress=llm_progress_callback, cancelled=job.cancel_event.is_set,
                           video_title=job.video_title, game=job.game,
                           video_path=job.video_path, report=job.report)
        job.release_pc()
        if job.cancel_event.is_set():
            raise _CancelledError()
        log(f"[ClipSelector] Done in {time.time() - t0:.1f}s — {len(clips)} clip(s) selected")
        job.add_progress(4, total_stages, "Selecting Clips", 75)

        if not clips:
            raise PipelineError("No clips selected. Try lowering Top N or check the video.")

        # Stage 5: Clip extraction (75% → 85%)
        if job.cancel_event.is_set():
            raise _CancelledError()
        job.add_progress(5, total_stages, "Extracting Clips", 75)
        log("[ClipExtractor] Starting...")
        t0 = time.time()
        clip_paths = extract_clips(job.config, clips, job.video_path)
        log(f"[ClipExtractor] Done in {time.time() - t0:.1f}s")
        job.add_progress(5, total_stages, "Extracting Clips", 77)

        # Stage 6: Edit the Shorts, then subtitles for the originals (85% → 95%).
        # The Shorts come first: the originals may get captions burned in.
        t0 = time.time()
        words = transcript_words(transcript)
        loudness = Loudness.from_wav(wav_path)
        shorts: list[dict] = []
        for n, (clip, clip_path) in enumerate(zip(clips, clip_paths)):
            if job.cancel_event.is_set():
                raise _CancelledError()
            job.add_progress(6, total_stages, "Editing Shorts", 77 + int(16 * n / len(clips)))
            job.report.progress("edit", n, len(clips))
            log(f"[Editor] Editing clip {n + 1} of {len(clips)}")
            shorts.append(_edit_short(job, clip, words, loudness, clip_path))
        broken = sum(s.get("vertical_status") != "done" for s in shorts)
        if broken:
            job.report.note(f"{broken} of {len(shorts)} clips couldn't be made into a Short. "
                            "Try Make again in Review.")
        log(f"[Editor] Done in {time.time() - t0:.1f}s")

        t0 = time.time()
        final_paths = generate_subtitles(job.config, clips, transcript, clip_paths)
        log(f"[SubtitleGenerator] Done in {time.time() - t0:.1f}s")
        job.add_progress(6, total_stages, "Editing Shorts", 95)

        # Stage 7: Why-chosen reports (95% → 100% if no shorts, else 95% → 98%)
        job.add_progress(7, total_stages, "Generating Reports", 97)
        log("[ReportGenerator] Writing selection reports...")
        t0 = time.time()
        result_clips: list[dict] = []
        for clip, clip_path, short in zip(clips, final_paths, shorts):
            if job.cancel_event.is_set():
                raise _CancelledError()
            report_path = generate_report(clip, scored_segments, transcript, clip_path, job.config)
            why_text = ""
            try:
                with open(report_path, encoding="utf-8") as fh:
                    why_text = fh.read()
            except OSError:
                pass

            # Generate thumbnail (non-fatal)
            thumb_path = generate_thumbnail(short["vertical_path"] or clip_path)

            result_clips.append({
                "path": clip_path,
                "name": os.path.basename(clip_path),
                "why_chosen": why_text,
                "report_path": report_path,
                "timestamp_range": _format_timestamp_range(clip.start, clip.end),
                "duration": f"{int(round(clip.end - clip.start))}s",
                "score": f"{clip.score:.2f}",
                "thumbnail_path": thumb_path,
                "start": clip.start,  # Add start time for subtitle generation
                "end": clip.end,      # Add end time for subtitle generation
                # Identity and review state (Discord review, GUI badges)
                "clip_id": uuid.uuid4().hex,
                "rank": clip.rank,
                "title": clip_text.clean_title(_clip_title(clip, scored_segments)),
                "description": clip.judgement.description if clip.judgement else "",
                # None = no suggestion; clip_text.text_fields fills in a default
                "hashtags": clip_text.with_game(
                    (clip.judgement.hashtags or None) if clip.judgement else None, job.game),
                "reason": clip.judgement.reason if clip.judgement else "",
                "review": "unreviewed",
                "reviewed_at": 0.0,
                "discard_after": 0.0,
                **short,
                "discord_message_id": "",
            })
        log(f"[ReportGenerator] Done in {time.time() - t0:.1f}s — {len(result_clips)} report(s)")
        job.add_progress(7, total_stages, "Generating Reports", 100)

        # Save transcript to JSON for subtitle burning in vertical formatter
        transcript_path = Path(job.config.output_dir) / "transcript.json"
        try:
            with open(transcript_path, "w", encoding="utf-8") as fh:
                json.dump(transcript.to_dict(), fh, indent=2)
            log(f"[ReportGenerator] Saved transcript to {transcript_path}")
        except Exception as exc:
            log(f"[ReportGenerator] Warning: Failed to save transcript: {exc}")

        job.result_clips = result_clips
        job.status = JobStatus.DONE
        log(f"[Job {job.job_id[:8]}] ✓ Pipeline complete — {len(result_clips)} clip(s) exported")
    except (_CancelledError, vod_cache.DownloadCancelled):
        job.status = JobStatus.CANCELLED
        job.error = "Cancelled by user"
        log(f"[Job {job.job_id[:8]}] ✗ Job cancelled")
    except PipelineError as exc:
        cancelled = job.cancel_event.is_set()
        job.error = "Cancelled by user" if cancelled else str(exc)
        job.status = JobStatus.CANCELLED if cancelled else JobStatus.FAILED
        log(f"[Job {job.job_id[:8]}] ✗ Pipeline error: {exc}")
    except Exception as exc:
        job.error = f"Unexpected error: {exc}"
        job.status = JobStatus.FAILED
        log(f"[Job {job.job_id[:8]}] ✗ Unexpected error: {exc}")
    finally:
        job.release_pc()

        # Remove the per-job logging handler
        pipeline_logger.removeHandler(handler)

        # Remove the per-job temp dir (extracted WAV etc.) whatever the outcome;
        # the streamed log already holds what is needed to debug a failure.
        shutil.rmtree(job.config.work_dir, ignore_errors=True)

        job.report.finish()
        job.finished_at = time.time()
        _persist(job)

        # Delete the uploaded source video now that the job is terminal.
        # Link jobs read from the VOD cache, which has its own expiry.
        _logger = logging.getLogger(__name__)
        if (CLEANUP_UPLOADS and job.source == "upload" and job.video_path
                and os.path.exists(job.video_path)):
            try:
                os.remove(job.video_path)
                _logger.info("[Cleanup] Deleted uploaded file: %s", job.video_path)
            except OSError as e:
                _logger.warning(
                    "[Cleanup] Failed to delete uploaded file %s: %s", job.video_path, e
                )

        # Signal all SSE subscribers that the stream is finished
        job.add_log("__DONE__")


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__, static_folder=None)


@app.route("/")
def index():
    """Serve the single-page frontend."""
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return send_from_directory(str(WEB_DIR), "index.html", max_age=0)
    return Response("web/index.html not found", status=404)


@app.route("/<any(css, js, fonts):folder>/<path:filename>")
def web_assets(folder: str, filename: str):
    """The page's own styles, scripts and fonts; nothing else in web/ is served."""
    types = {".js": "text/javascript", ".css": "text/css"}
    # max_age=0: browsers check for a new version, so an update shows at once
    return send_from_directory(str(WEB_DIR / folder), filename, max_age=0,
                               mimetype=types.get(os.path.splitext(filename)[1]))


@app.route("/mini-editor")
def serve_mini_editor():
    """Serve the Mini Video Editor single-page app."""
    mini_editor_path = WEB_DIR / "mini_editor.html"
    if mini_editor_path.exists():
        return send_from_directory(str(WEB_DIR), "mini_editor.html")
    return Response("web/mini_editor.html not found", status=404)


@app.route("/output/<path:filename>")
def serve_output(filename: str):
    """Serve completed clip files for download."""
    return send_from_directory(str(OUTPUT_DIR), filename)


# ---------------------------------------------------------------------------
# API: Jobs
# ---------------------------------------------------------------------------

@app.route("/api/jobs", methods=["GET"])
def list_jobs():
    """Return all jobs ordered by creation time (newest first)."""
    with _jobs_lock:
        jobs_snapshot = list(_jobs.values())
    jobs_snapshot.sort(key=lambda j: j.created_at, reverse=True)
    return jsonify([_job_summary(j) for j in jobs_snapshot])


@app.route("/api/jobs/<job_id>", methods=["GET"])
def get_job(job_id: str):
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(_job_detail(job))


@app.route("/api/jobs", methods=["POST"])
def create_job():
    """Accept a video upload (or YouTube URL) and enqueue a new pipeline job."""
    reuse_video_path = request.form.get("reuse_video_path", "").strip()
    youtube_url = request.form.get("youtube_url", "").strip()

    if reuse_video_path:
        # Re-run path: use an existing server-side file instead of uploading.
        # Only files inside UPLOADS_DIR are accepted: the job deletes its
        # source video when it finishes, so an arbitrary path here would let
        # any client delete any file the server can write.
        resolved = Path(os.path.realpath(reuse_video_path))
        uploads_root = Path(os.path.realpath(UPLOADS_DIR))
        if uploads_root not in resolved.parents:
            return jsonify({"error": "reuse_video_path must point to a file in the uploads directory"}), 400
        if not resolved.is_file():
            return jsonify({"error": "Original video file no longer exists on the server"}), 400
        upload_path = resolved
    elif youtube_url:
        # Link job: the video is downloaded inside the job (stage 0), so the
        # request returns at once and progress shows in the job's log.
        if not youtube_url.startswith(("http://", "https://")):
            return jsonify({"error": "Enter a full video link starting with https://"}), 400
        upload_path = None
    else:
        if "video" not in request.files:
            return jsonify({"error": "No video file provided"}), 400

        video_file = request.files["video"]
        if not video_file.filename:
            return jsonify({"error": "Empty filename"}), 400

        # Save uploaded video
        safe_name = _safe_filename(video_file.filename)
        upload_path = UPLOADS_DIR / safe_name
        video_file.save(str(upload_path))

    def fail(message: str):
        # Don't leave a fresh upload behind for a job that never ran
        if upload_path is not None and not reuse_video_path and CLEANUP_UPLOADS:
            try:
                os.remove(upload_path)
            except OSError:
                pass
        return jsonify({"error": message}), 400

    form = request.form
    output_dir = form.get("output_dir", "").strip()
    if output_dir.startswith(("http://", "https://", "ftp://")):
        return fail(f"Invalid output directory: '{output_dir}'. "
                    "Output directory must be a local file path, not a URL.")
    fields = {k: k for k in ("top_n", "whisper_model", "language", "llm_enabled", "llm_model",
                             "download_quality", "edit_style")}
    fields["youtube_quality"] = "download_quality"
    try:
        options = {key: validate_setting(key, form[name])
                   for name, key in fields.items() if form.get(name, "").strip()}
        extras = _clean_extras(form)
        job = _create_url_job(
            youtube_url if upload_path is None else "",
            "gui-url" if upload_path is None else "upload", options, extras=extras,
            video_path=str(upload_path) if upload_path else "", output_dir=output_dir,
            batch_id=form.get("batch_id", "").strip()[:64])
    except (ValueError, PipelineError) as exc:
        return fail(str(exc))
    return jsonify({"job_id": job.job_id, "status": job.status}), 201


@app.route("/api/jobs/<job_id>/log-stream")
def job_log_stream(job_id: str):
    """SSE endpoint — streams log lines for a job as they are produced."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404

    def generate() -> Iterator[str]:
        q = job.subscribe()
        try:
            while True:
                try:
                    line = q.get(timeout=30)
                except queue.Empty:
                    # Send a keep-alive comment so the connection stays open
                    yield ": keep-alive\n\n"
                    continue

                if line == "__DONE__":
                    yield f"data: {json.dumps({'type': 'done', 'status': job.status})}\n\n"
                    break

                if line.startswith("__PROGRESS__:"):
                    payload = line[len("__PROGRESS__:"):]
                    yield f"data: {payload}\n\n"
                    continue

                if line.startswith("__LLM_PROGRESS__:"):
                    payload = line[len("__LLM_PROGRESS__:"):]
                    yield f"data: {payload}\n\n"
                    continue

                yield f"data: {json.dumps({'type': 'log', 'line': line})}\n\n"
        finally:
            job.unsubscribe(q)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/api/jobs/<job_id>/clips/<int:clip_index>/download")
def download_clip(job_id: str, clip_index: int):
    """Download a specific clip from a completed job."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    if job.status != JobStatus.DONE:
        return jsonify({"error": "Job not complete"}), 400
    if clip_index < 0 or clip_index >= len(job.result_clips):
        return jsonify({"error": "Clip index out of range"}), 404
    if _stale_clip_ref(job, clip_index):
        return _STALE_CLIP_RESPONSE()

    clip_path = job.result_clips[clip_index]["path"]
    if request.args.get("vertical") == "1":
        clip_path = job.result_clips[clip_index].get("vertical_path") or ""
    if not clip_path or not os.path.exists(clip_path):
        return jsonify({"error": "Clip file not found on disk"}), 404

    return send_file(
        clip_path,
        as_attachment=True,
        download_name=os.path.basename(clip_path),
        mimetype="video/mp4",
    )


@app.route("/api/jobs/<job_id>/clips/<int:clip_index>/thumbnail")
def clip_thumbnail(job_id: str, clip_index: int):
    """Serve a clip's thumbnail image (works for any output directory)."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    if clip_index < 0 or clip_index >= len(job.result_clips):
        return jsonify({"error": "Clip index out of range"}), 404
    if _stale_clip_ref(job, clip_index):
        return _STALE_CLIP_RESPONSE()
    thumb_path = job.result_clips[clip_index].get("thumbnail_path")
    if not thumb_path or not os.path.exists(thumb_path):
        return jsonify({"error": "Thumbnail not found"}), 404
    return send_file(thumb_path, mimetype="image/jpeg")


@app.route("/api/jobs/<job_id>/download-all")
def download_all_clips(job_id: str):
    """Stream a zip archive of all clips for a completed job."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    if job.status != JobStatus.DONE:
        return jsonify({"error": "Job not complete"}), 400
    if len(job.result_clips) < 2:
        return jsonify({"error": "Job has fewer than 2 clips"}), 400

    return send_file(
        ready_export.zip_files([(c["path"], os.path.basename(c["path"])) for c in job.result_clips
                                if os.path.exists(c["path"])]),
        mimetype="application/zip", as_attachment=True,
        download_name=f"clips_{job_id[:8]}.zip")


@app.route("/api/jobs/<job_id>/cancel", methods=["POST"])
def cancel_job(job_id: str):
    """Signal a running job to stop at the next checkpoint."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    if job.status not in (JobStatus.QUEUED, JobStatus.RUNNING):
        return jsonify({"error": f"Job is already {job.status} and cannot be cancelled"}), 400
    job.cancel_event.set()
    return jsonify({"job_id": job_id, "status": "cancelling"}), 200


@app.route("/api/jobs/<job_id>/clips/<int:clip_index>/delete", methods=["DELETE", "POST"])
def delete_clip(job_id: str, clip_index: int):
    """Delete a specific clip and its associated files from a completed job."""
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    
    if clip_index < 0 or clip_index >= len(job.result_clips):
        return jsonify({"error": "Invalid clip index"}), 400
    
    with _review_lock:
        if _stale_clip_ref(job, clip_index):
            return _STALE_CLIP_RESPONSE()
        clip = job.result_clips[clip_index]
        if clip.get("upload_status") == "uploading":
            return jsonify({"error": "That Short is being uploaded right now"}), 400
        deleted_files, errors = _delete_clip_files(clip)
        # Remove the clip from the job's result_clips list
        job.result_clips.pop(clip_index)
    _persist(job)

    return jsonify({
        "success": True,
        "deleted_files": deleted_files,
        "errors": errors,
        "remaining_clips": len(job.result_clips)
    }), 200


# ---------------------------------------------------------------------------
# API: Ollama models
# ---------------------------------------------------------------------------

@app.route("/api/ollama/models", methods=["GET"])
def list_ollama_models():
    """Return a list of locally available Ollama models via the Ollama HTTP API."""
    import requests as _requests

    # Build the tags URL from the configured LLM endpoint
    from config import Config as _Cfg
    _tmp_cfg = _Cfg(work_dir="/tmp")
    endpoint = _tmp_cfg.llm_endpoint.rstrip("/")
    if endpoint.endswith("/api/generate"):
        base_url = endpoint[: -len("/api/generate")]
    else:
        base_url = endpoint

    tags_url = f"{base_url}/api/tags"

    try:
        response = _requests.get(tags_url, timeout=5)
    except Exception as exc:
        return jsonify({"error": f"Could not reach Ollama at {tags_url}: {exc}", "models": []}), 200

    if response.status_code != 200:
        return jsonify({"error": f"Ollama returned HTTP {response.status_code}", "models": []}), 200

    try:
        data = response.json()
        raw_models = data.get("models", [])
        # Keep full name but strip ":latest" only (it's redundant noise).
        # Other tags like ":1b", ":7b-instruct" are meaningful and must be preserved.
        models = []
        seen = set()
        for entry in raw_models:
            name = entry.get("name", "") if isinstance(entry, dict) else str(entry)
            # Only strip the tag if it's literally ":latest"
            if name.endswith(":latest"):
                name = name[: -len(":latest")]
            if name and name not in seen:
                seen.add(name)
                models.append(name)
        return jsonify({"models": models, "error": None})
    except Exception as exc:
        return jsonify({"error": f"Failed to parse Ollama response: {exc}", "models": []}), 200


# ---------------------------------------------------------------------------
# API: Mini Video Editor
# ---------------------------------------------------------------------------

@app.route("/api/mini-editor/session", methods=["POST"])
def create_mini_editor_session():
    """Initialize a mini video editor session.
    
    Request JSON:
        {
            "clip_batch_id": str,           # Job ID or batch identifier
            "reference_clip_path": str      # Path to the reference clip (first clip)
        }
    
    Response JSON:
        {
            "session_id": str,              # UUID for the session
            "clips": [                      # List of clips in the batch
                {
                    "path": str,
                    "name": str,
                    "resolution": [int, int]  # [width, height]
                }
            ],
            "reference_clip": {             # Details of the reference clip
                "path": str,
                "name": str,
                "resolution": [int, int]
            },
            "error": str | null,
            "version": str                  # Backend version for debugging
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400
    
    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400
        
        clip_batch_id = data.get("clip_batch_id")
        reference_clip_path = data.get("reference_clip_path")
        
        # Validate required fields
        if not clip_batch_id:
            return jsonify({"error": "clip_batch_id is required"}), 400
        if not reference_clip_path:
            return jsonify({"error": "reference_clip_path is required"}), 400
        
        # Check if reference clip exists
        if not os.path.exists(reference_clip_path):
            return jsonify({"error": f"Reference clip not found: {reference_clip_path}"}), 404
        
        # Get the job to retrieve all clips in the batch
        job = _get_job(clip_batch_id)
        if job is None:
            return jsonify({"error": f"Job not found: {clip_batch_id}"}), 404
        
        if job.status != JobStatus.DONE:
            return jsonify({"error": "Job is not complete yet"}), 400
        
        if not job.result_clips:
            return jsonify({"error": "Job has no clips"}), 400
        
        # Get resolution of reference clip using FFprobe
        import subprocess
        ffprobe_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            reference_clip_path,
        ]
        
        result = subprocess.run(
            ffprobe_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        
        if result.returncode != 0:
            return jsonify({
                "error": f"Failed to get video resolution: {result.stderr[:200]}"
            }), 500
        
        try:
            probe_data = json.loads(result.stdout)
            streams = probe_data.get("streams", [])
            if not streams:
                return jsonify({"error": "No video stream found in reference clip"}), 400
            
            frame_width = streams[0].get("width")
            frame_height = streams[0].get("height")
            
            if not frame_width or not frame_height:
                return jsonify({"error": "Could not determine video resolution"}), 400
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            return jsonify({"error": f"Failed to parse FFprobe output: {exc}"}), 500
        
        reference_resolution = (frame_width, frame_height)
        
        # Run facecam detection on reference clip
        config = Config(work_dir=tempfile.gettempdir())
        relocator = FacecamRelocator()
        facecam_region = relocator.detect_facecam(
            clip_path=reference_clip_path,
            frame_width=frame_width,
            frame_height=frame_height,
            config=config,
        )
        
        # If detection fails, create a default region (will be handled by frontend)
        if facecam_region is None:
            # Create a default facecam region in top-right corner (common placement)
            # Use 15% of frame area as default
            default_width = int(frame_width * 0.4)
            default_height = int(frame_height * 0.4)
            default_x = frame_width - default_width - 10
            default_y = 10
            
            from pipeline.models import FacecamRegion
            facecam_region = FacecamRegion(
                x=default_x,
                y=default_y,
                width=default_width,
                height=default_height,
                corner="top-right",
                confidence=0.0,  # Zero confidence indicates default/manual placement
            )
        
        # Compute canvas layout
        from pipeline.frame_reformatter import compute_canvas_layout
        canvas_layout = compute_canvas_layout(config)
        
        # Create session
        session = _session_store.create_session(
            clip_batch_id=clip_batch_id,
            reference_clip_path=reference_clip_path,
            reference_resolution=reference_resolution,
            facecam_region=facecam_region,
            canvas_layout=canvas_layout,
        )
        
        # Build clips list with resolution info
        clips = []
        for clip_data in job.result_clips:
            clip_path = clip_data["path"]
            
            # Get resolution for each clip
            ffprobe_cmd = [
                "ffprobe",
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "json",
                clip_path,
            ]
            
            result = subprocess.run(
                ffprobe_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            
            if result.returncode == 0:
                try:
                    probe_data = json.loads(result.stdout)
                    streams = probe_data.get("streams", [])
                    if streams:
                        clip_width = streams[0].get("width", frame_width)
                        clip_height = streams[0].get("height", frame_height)
                    else:
                        clip_width, clip_height = frame_width, frame_height
                except (json.JSONDecodeError, KeyError, IndexError):
                    clip_width, clip_height = frame_width, frame_height
            else:
                # Fallback to reference resolution if probe fails
                clip_width, clip_height = frame_width, frame_height
            
            clips.append({
                "path": clip_path,
                "name": clip_data["name"],
                "resolution": [clip_width, clip_height],
            })
        
        # Build reference clip info
        reference_clip = {
            "path": reference_clip_path,
            "name": os.path.basename(reference_clip_path),
            "resolution": [frame_width, frame_height],
        }
        
        return jsonify({
            "session_id": session.session_id,
            "clips": clips,
            "reference_clip": reference_clip,
            "error": None,
            "version": "2.0-crop",  # Version identifier to verify server restart
        }), 201
        
    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in create_mini_editor_session")
        return jsonify({
            "session_id": None,
            "clips": [],
            "reference_clip": None,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/detect", methods=["POST"])
def detect_facecam_endpoint():
    """Detect facecam region in a clip using FacecamRelocator.
    
    Request JSON:
        {
            "clip_path": str,           # Path to the clip file
            "frame_width": int,         # Frame width in pixels
            "frame_height": int,        # Frame height in pixels
            "config": dict (optional)   # Config overrides
        }
    
    Response JSON:
        {
            "facecam_region": {
                "x": int,
                "y": int,
                "width": int,
                "height": int,
                "corner": str,
                "confidence": float
            } | null,
            "error": str | null,
            "cached": bool              # True if result was from cache
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400
    
    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400
        
        clip_path = data.get("clip_path")
        frame_width = data.get("frame_width")
        frame_height = data.get("frame_height")
        
        # Validate required fields
        if not clip_path:
            return jsonify({"error": "clip_path is required"}), 400
        if not frame_width or not isinstance(frame_width, int):
            return jsonify({"error": "frame_width must be an integer"}), 400
        if not frame_height or not isinstance(frame_height, int):
            return jsonify({"error": "frame_height must be an integer"}), 400
        
        # Check if clip exists
        if not os.path.exists(clip_path):
            return jsonify({"error": f"Clip not found: {clip_path}"}), 404
        
        # Get file modification time for cache invalidation
        try:
            mtime = os.path.getmtime(clip_path)
        except OSError:
            mtime = 0
        
        # Build cache key
        cache_key = (clip_path, frame_width, frame_height, mtime)
        
        # Check cache first
        with _detection_cache_lock:
            cached_result = _detection_cache.get(cache_key)
        
        if cached_result is not None:
            # Cache hit - return cached result
            return jsonify({
                **cached_result,
                "cached": True
            }), 200
        
        # Cache miss - run detection
        # Build config (use defaults, allow overrides)
        config_overrides = data.get("config", {})
        config = Config(work_dir=tempfile.gettempdir())
        
        # Apply config overrides if provided
        for key, value in config_overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        # Run detection
        relocator = FacecamRelocator()
        facecam_region = relocator.detect_facecam(
            clip_path=clip_path,
            frame_width=frame_width,
            frame_height=frame_height,
            config=config,
        )
        
        # Build result
        if facecam_region is None:
            # Determine reason for detection failure
            # Check area fraction to give a more specific reason
            reason = "no_pip_detected"
            # We can't know the exact reason without more info, but we can
            # provide a structured error with fallback options
            result = {
                "facecam_region": None,
                "error": "No valid facecam region detected",
                "reason": reason,
                "offer_manual_selection": True,
                "offer_fallback": True,
            }
        else:
            result = {
                "facecam_region": {
                    "x": facecam_region.x,
                    "y": facecam_region.y,
                    "width": facecam_region.width,
                    "height": facecam_region.height,
                    "corner": facecam_region.corner,
                    "confidence": facecam_region.confidence,
                },
                "error": None,
                "reason": None,
                "offer_manual_selection": False,
                "offer_fallback": False,
            }
        
        # Store in cache
        with _detection_cache_lock:
            _detection_cache[cache_key] = result
        
        # Return result with cached=False
        return jsonify({
            **result,
            "cached": False
        }), 200
        
    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in detect_facecam_endpoint")
        return jsonify({
            "facecam_region": None,
            "error": f"Internal error: {str(exc)}",
            "cached": False
        }), 500


@app.route("/api/mini-editor/manual-region", methods=["POST"])
def set_manual_region_endpoint():
    """Accept a manually-drawn bounding box and store it in the session.

    Allows users to manually specify a facecam region when auto-detection fails.
    The region is validated against area fraction constraints before being stored.

    Request JSON:
        {
            "session_id": str,
            "facecam_region": {
                "x": int, "y": int, "width": int, "height": int,
                "corner": str (optional), "confidence": float (optional)
            }
        }

    Response JSON:
        { "facecam_region": { ... }, "error": str | null }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")
        facecam_region_data = data.get("facecam_region")

        if not session_id:
            return jsonify({"error": "session_id is required"}), 400
        if not facecam_region_data:
            return jsonify({"error": "facecam_region is required"}), 400

        for fld in ["x", "y", "width", "height"]:
            if fld not in facecam_region_data:
                return jsonify({"error": f"facecam_region.{fld} is required"}), 400

        session = _session_store.get_session(session_id)
        if session is None:
            return jsonify({"error": f"Session not found or expired: {session_id}"}), 404

        frame_width, frame_height = session.reference_resolution

        try:
            x = int(facecam_region_data["x"])
            y = int(facecam_region_data["y"])
            width = int(facecam_region_data["width"])
            height = int(facecam_region_data["height"])
        except (ValueError, TypeError) as exc:
            return jsonify({"error": f"Invalid facecam_region values: {exc}"}), 400

        if x < 0 or y < 0:
            return jsonify({"error": "facecam_region x and y must be >= 0"}), 400
        if width <= 0 or height <= 0:
            return jsonify({"error": "facecam_region width and height must be > 0"}), 400
        if x + width > frame_width:
            return jsonify({"error": f"facecam_region extends beyond frame width ({frame_width})"}), 400
        if y + height > frame_height:
            return jsonify({"error": f"facecam_region extends beyond frame height ({frame_height})"}), 400

        config = Config(work_dir=tempfile.gettempdir())
        frame_area = frame_width * frame_height
        region_area = width * height
        area_fraction = region_area / frame_area

        if area_fraction < config.facecam_min_area_fraction:
            return jsonify({
                "error": (
                    f"Region area fraction ({area_fraction:.3f}) is below minimum "
                    f"({config.facecam_min_area_fraction}). The region is too small."
                )
            }), 400
        if area_fraction > config.facecam_max_area_fraction:
            return jsonify({
                "error": (
                    f"Region area fraction ({area_fraction:.3f}) exceeds maximum "
                    f"({config.facecam_max_area_fraction}). The region is too large."
                )
            }), 400

        # Compute corner from position if not provided
        center_x = x + width / 2
        center_y = y + height / 2
        if center_x < frame_width / 2:
            computed_corner = "top-left" if center_y < frame_height / 2 else "bottom-left"
        else:
            computed_corner = "top-right" if center_y < frame_height / 2 else "bottom-right"

        corner = facecam_region_data.get("corner", computed_corner)
        confidence = float(facecam_region_data.get("confidence", 1.0))

        from pipeline.models import FacecamRegion as _FacecamRegion
        new_region = _FacecamRegion(
            x=x, y=y, width=width, height=height,
            corner=corner, confidence=confidence,
        )

        # Push current region to undo history before updating
        session.push_undo(session.facecam_region)
        session.facecam_region = new_region
        session.refresh_expiry()

        return jsonify({
            "facecam_region": {
                "x": new_region.x,
                "y": new_region.y,
                "width": new_region.width,
                "height": new_region.height,
                "corner": new_region.corner,
                "confidence": new_region.confidence,
            },
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in set_manual_region_endpoint")
        return jsonify({"error": f"Internal error: {str(exc)}"}), 500


@app.route("/api/mini-editor/fallback", methods=["POST"])
def set_fallback_fill_endpoint():
    """Set use_fallback_fill=True on the session.

    When fallback fill is enabled, the vertical formatter will use blurred
    gameplay fill in the top region instead of a facecam overlay.

    Request JSON:
        { "session_id": str }

    Response JSON:
        { "use_fallback_fill": bool, "error": str | null }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")
        if not session_id:
            return jsonify({"error": "session_id is required"}), 400

        session = _session_store.get_session(session_id)
        if session is None:
            return jsonify({"error": f"Session not found or expired: {session_id}"}), 404

        session.settings["use_fallback_fill"] = True
        session.refresh_expiry()

        return jsonify({
            "use_fallback_fill": True,
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in set_fallback_fill_endpoint")
        return jsonify({"error": f"Internal error: {str(exc)}"}), 500


@app.route("/api/mini-editor/preview", methods=["POST"])
def generate_preview_endpoint():
    """Generate a preview image showing the vertical canvas with facecam placement.


    Request JSON:
        {
            "clip_path": str,           # Path to the clip file
            "facecam_region": {         # Facecam region to preview
                "x": int,
                "y": int,
                "width": int,
                "height": int,
                "corner": str,
                "confidence": float
            },
            "frame_width": int,         # Source frame width
            "frame_height": int,        # Source frame height
            "config": dict (optional)   # Config overrides
        }
    
    Response JSON:
        {
            "preview_image_url": str,   # URL to the preview image
            "canvas_layout": {          # Canvas layout used
                "canvas_width": int,
                "canvas_height": int,
                "facecam_x": int,
                "facecam_y": int,
                "facecam_width": int,
                "facecam_height": int,
                "gameplay_x": int,
                "gameplay_y": int,
                "gameplay_width": int,
                "gameplay_height": int
            },
            "error": str | null,
            "cached": bool              # True if result was from cache
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400
    
    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400
        
        clip_path = data.get("clip_path")
        facecam_region_data = data.get("facecam_region")
        frame_width = data.get("frame_width")
        frame_height = data.get("frame_height")
        
        # Validate required fields
        if not clip_path:
            return jsonify({"error": "clip_path is required"}), 400
        if not facecam_region_data:
            return jsonify({"error": "facecam_region is required"}), 400
        if not frame_width or not isinstance(frame_width, int):
            return jsonify({"error": "frame_width must be an integer"}), 400
        if not frame_height or not isinstance(frame_height, int):
            return jsonify({"error": "frame_height must be an integer"}), 400
        
        # Validate facecam_region structure
        required_region_fields = ["x", "y", "width", "height", "corner", "confidence"]
        for field in required_region_fields:
            if field not in facecam_region_data:
                return jsonify({"error": f"facecam_region.{field} is required"}), 400
        
        # Check if clip exists
        if not os.path.exists(clip_path):
            return jsonify({"error": f"Clip not found: {clip_path}"}), 404
        
        # Get file modification time for cache invalidation
        try:
            mtime = os.path.getmtime(clip_path)
        except OSError:
            mtime = 0
        
        # Build cache key based on facecam region coordinates
        cache_key = (
            clip_path,
            facecam_region_data["x"],
            facecam_region_data["y"],
            facecam_region_data["width"],
            facecam_region_data["height"],
            mtime
        )
        
        # Check cache first
        with _preview_cache_lock:
            cached_preview_path = _preview_cache.get(cache_key)
        
        if cached_preview_path and os.path.exists(cached_preview_path):
            # Cache hit - return cached preview
            _logger = logging.getLogger(__name__)
            _logger.info(f"Preview cache HIT for {cache_key}")
            
            # Build config to get canvas layout
            config_overrides = data.get("config", {})
            config = Config(work_dir=tempfile.gettempdir())
            for key, value in config_overrides.items():
                if hasattr(config, key):
                    setattr(config, key, value)
            
            from pipeline.frame_reformatter import compute_canvas_layout
            canvas_layout = compute_canvas_layout(config)
            
            preview_filename = os.path.basename(cached_preview_path)
            return jsonify({
                "preview_image_url": f"/output/{preview_filename}",
                "canvas_layout": {
                    "canvas_width": canvas_layout.canvas_width,
                    "canvas_height": canvas_layout.canvas_height,
                    "facecam_x": canvas_layout.facecam_x,
                    "facecam_y": canvas_layout.facecam_y,
                    "facecam_width": canvas_layout.facecam_width,
                    "facecam_height": canvas_layout.facecam_height,
                    "gameplay_x": canvas_layout.gameplay_x,
                    "gameplay_y": canvas_layout.gameplay_y,
                    "gameplay_width": canvas_layout.gameplay_width,
                    "gameplay_height": canvas_layout.gameplay_height,
                },
                "error": None,
                "cached": True
            }), 200
        
        # Cache miss - generate preview
        _logger = logging.getLogger(__name__)
        _logger.info(f"Preview cache MISS for {cache_key} - generating new preview")
        
        # Build config (use defaults, allow overrides)
        config_overrides = data.get("config", {})
        config = Config(work_dir=tempfile.gettempdir())
        
        # Apply config overrides if provided
        for key, value in config_overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        # Compute canvas layout
        from pipeline.frame_reformatter import compute_canvas_layout, FrameReformatter
        canvas_layout = compute_canvas_layout(config)
        
        # Reconstruct FacecamRegion from data
        from pipeline.models import FacecamRegion
        facecam_region = FacecamRegion(
            x=facecam_region_data["x"],
            y=facecam_region_data["y"],
            width=facecam_region_data["width"],
            height=facecam_region_data["height"],
            corner=facecam_region_data["corner"],
            confidence=facecam_region_data["confidence"],
        )
        
        # Generate preview image using FFmpeg
        # We'll extract a single frame from the clip and apply the vertical formatting
        import subprocess
        
        # Create output path for preview image (use lower resolution for performance)
        preview_width = 540  # Half of 1080 for faster generation
        preview_height = 960  # Half of 1920
        
        # Generate unique filename for preview
        preview_filename = f"preview_{uuid.uuid4().hex[:8]}.jpg"
        preview_path = OUTPUT_DIR / preview_filename
        
        # Build FFmpeg filter for preview
        # For vertical shorts, we want to CROP the gameplay region to 9:16, not letterbox it
        # 1. Crop the center of the source video to 9:16 aspect ratio for gameplay
        # 2. Scale it to fit the gameplay region height
        # 3. Pad to full canvas size with black (gameplay at bottom)
        # 4. Crop and scale facecam from source
        # 5. Overlay facecam on top
        
        reformatter = FrameReformatter()
        
        # Calculate crop dimensions for 9:16 gameplay region
        # Target aspect ratio for gameplay: 9:16
        gameplay_target_w = canvas_layout.gameplay_width
        gameplay_target_h = canvas_layout.gameplay_height
        gameplay_aspect = gameplay_target_w / gameplay_target_h  # 9/16 = 0.5625
        
        # Source aspect ratio
        src_aspect = frame_width / frame_height
        
        # Crop source to match gameplay aspect ratio (9:16)
        if src_aspect > gameplay_aspect:
            # Source is wider - crop width
            crop_h = frame_height
            crop_w = round(frame_height * gameplay_aspect)
            crop_x = (frame_width - crop_w) // 2  # Center horizontally
            crop_y = 0
        else:
            # Source is taller - crop height
            crop_w = frame_width
            crop_h = round(frame_width / gameplay_aspect)
            crop_x = 0
            crop_y = (frame_height - crop_h) // 2  # Center vertically
        
        # Build gameplay filter: crop to 9:16, scale to gameplay region, pad to canvas
        gameplay_filter = (
            f"crop={crop_w}:{crop_h}:{crop_x}:{crop_y},"
            f"scale={gameplay_target_w}:{gameplay_target_h},"
            f"pad={canvas_layout.canvas_width}:{canvas_layout.canvas_height}:0:{canvas_layout.gameplay_y}:black"
        )
        
        # Build facecam crop and scale filter
        # Crop facecam from source, scale to fit facecam region on canvas
        facecam_crop = f"crop={facecam_region.width}:{facecam_region.height}:{facecam_region.x}:{facecam_region.y}"
        facecam_scale = f"scale={canvas_layout.facecam_width}:{canvas_layout.facecam_height}"
        
        _logger = logging.getLogger(__name__)
        _logger.info(f"Gameplay crop: {crop_w}x{crop_h} at ({crop_x},{crop_y}) from {frame_width}x{frame_height}")
        _logger.info(f"Gameplay filter: {gameplay_filter}")
        _logger.info(f"Facecam crop: {facecam_crop}, scale: {facecam_scale}")
        
        # Complete filter chain:
        # [0:v] -> split into two streams
        # Stream 1: crop and build canvas with gameplay in bottom region -> [canvas]
        # Stream 2: crop and scale facecam -> [facecam]
        # [canvas][facecam] -> overlay facecam on top -> scale to preview size -> output
        filter_complex = (
            f"[0:v]split=2[v1][v2];"
            f"[v1]{gameplay_filter}[canvas];"
            f"[v2]{facecam_crop},{facecam_scale}[facecam];"
            f"[canvas][facecam]overlay={canvas_layout.facecam_x}:{canvas_layout.facecam_y},"
            f"scale={preview_width}:{preview_height}[out]"
        )
        
        # Debug logging
        _logger = logging.getLogger(__name__)
        _logger.info(f"Preview filter_complex: {filter_complex}")
        _logger.info(f"Canvas layout: facecam=({canvas_layout.facecam_x},{canvas_layout.facecam_y},{canvas_layout.facecam_width}x{canvas_layout.facecam_height}), gameplay=({canvas_layout.gameplay_x},{canvas_layout.gameplay_y},{canvas_layout.gameplay_width}x{canvas_layout.gameplay_height})")
        
        # Run FFmpeg to generate preview image
        ffmpeg_cmd = [
            "ffmpeg",
            "-ss", "1",  # Seek to 1 second
            "-i", clip_path,
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-frames:v", "1",  # Extract single frame
            "-q:v", "2",  # High quality JPEG
            "-y",  # Overwrite output
            str(preview_path),
        ]
        
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        
        if result.returncode != 0:
            _logger = logging.getLogger(__name__)
            _logger.error(f"FFmpeg preview generation failed: {result.stderr}")
            return jsonify({
                "preview_image_url": None,
                "canvas_layout": None,
                "error": f"Failed to generate preview: {result.stderr[:200]}",
                "cached": False
            }), 500
        
        # Store in cache
        with _preview_cache_lock:
            _preview_cache[cache_key] = str(preview_path)
        
        # Return result
        return jsonify({
            "preview_image_url": f"/output/{preview_filename}",
            "canvas_layout": {
                "canvas_width": canvas_layout.canvas_width,
                "canvas_height": canvas_layout.canvas_height,
                "facecam_x": canvas_layout.facecam_x,
                "facecam_y": canvas_layout.facecam_y,
                "facecam_width": canvas_layout.facecam_width,
                "facecam_height": canvas_layout.facecam_height,
                "gameplay_x": canvas_layout.gameplay_x,
                "gameplay_y": canvas_layout.gameplay_y,
                "gameplay_width": canvas_layout.gameplay_width,
                "gameplay_height": canvas_layout.gameplay_height,
            },
            "error": None,
            "cached": False
        }), 200
        
    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in generate_preview_endpoint")
        return jsonify({
            "preview_image_url": None,
            "canvas_layout": None,
            "error": f"Internal error: {str(exc)}",
            "cached": False
        }), 500


@app.route("/api/mini-editor/confirm", methods=["POST"])
def confirm_placement_endpoint():
    """Confirm facecam placement and create a VerticalFormattingJob.

    Request JSON:
        {
            "session_id": str,          # Active editor session ID
            "facecam_region": {         # Confirmed facecam placement
                "x": int,
                "y": int,
                "width": int,
                "height": int,
                "corner": str,
                "confidence": float
            },
            "settings": dict (optional) # User settings (backup, naming, etc.)
        }

    Response JSON:
        {
            "job_id": str,              # UUID for the formatting job
            "status": str,              # "queued"
            "error": str | null
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")
        facecam_region_data = data.get("facecam_region")
        settings = data.get("settings", {})

        # Validate required fields
        if not session_id:
            return jsonify({"error": "session_id is required"}), 400
        if not facecam_region_data:
            return jsonify({"error": "facecam_region is required"}), 400

        # Validate facecam_region structure
        required_region_fields = ["x", "y", "width", "height", "corner", "confidence"]
        for fld in required_region_fields:
            if fld not in facecam_region_data:
                return jsonify({"error": f"facecam_region.{fld} is required"}), 400

        # Look up session
        session = _session_store.get_session(session_id)
        if session is None:
            return jsonify({"error": f"Session not found or expired: {session_id}"}), 404

        # Reconstruct FacecamRegion
        from pipeline.models import FacecamRegion as _FacecamRegion
        try:
            facecam_region = _FacecamRegion(
                x=int(facecam_region_data["x"]),
                y=int(facecam_region_data["y"]),
                width=int(facecam_region_data["width"]),
                height=int(facecam_region_data["height"]),
                corner=str(facecam_region_data["corner"]),
                confidence=float(facecam_region_data["confidence"]),
            )
        except (ValueError, TypeError) as exc:
            return jsonify({"error": f"Invalid facecam_region values: {exc}"}), 400

        # Validate facecam_region bounds against reference resolution
        frame_width, frame_height = session.reference_resolution

        # Auto-clamp region to frame bounds instead of rejecting
        # This allows users to confirm whatever they see in the preview
        _logger = logging.getLogger(__name__)
        
        # Clamp negative positions to 0
        if facecam_region.x < 0:
            _logger.warning(f"Clamping facecam x from {facecam_region.x} to 0")
            facecam_region.x = 0
        if facecam_region.y < 0:
            _logger.warning(f"Clamping facecam y from {facecam_region.y} to 0")
            facecam_region.y = 0
        
        # Ensure width and height are positive
        if facecam_region.width <= 0:
            return jsonify({"error": "facecam_region.width must be > 0"}), 400
        if facecam_region.height <= 0:
            return jsonify({"error": "facecam_region.height must be > 0"}), 400

        # A region that starts outside the frame cannot be clamped into it
        # (the clamped width/height would be zero or negative).
        if facecam_region.x >= frame_width or facecam_region.y >= frame_height:
            return jsonify({
                "error": (
                    f"facecam_region starts outside the {frame_width}x{frame_height} frame "
                    f"(x={facecam_region.x}, y={facecam_region.y})"
                )
            }), 400

        # Clamp region to stay within frame bounds
        if facecam_region.x + facecam_region.width > frame_width:
            old_width = facecam_region.width
            facecam_region.width = frame_width - facecam_region.x
            _logger.warning(
                f"Clamping facecam width from {old_width} to {facecam_region.width} "
                f"to fit within frame (x={facecam_region.x}, frame_width={frame_width})"
            )
        
        if facecam_region.y + facecam_region.height > frame_height:
            old_height = facecam_region.height
            facecam_region.height = frame_height - facecam_region.y
            _logger.warning(
                f"Clamping facecam height from {old_height} to {facecam_region.height} "
                f"to fit within frame (y={facecam_region.y}, frame_height={frame_height})"
            )

        # Validate area fraction (the usual range is 1%–30% of the frame)
        # Relax this to just a warning instead of rejection
        frame_area = frame_width * frame_height
        region_area = facecam_region.width * facecam_region.height
        area_fraction = region_area / frame_area

        config = Config(work_dir=tempfile.gettempdir())
        min_fraction = config.facecam_min_area_fraction
        max_fraction = config.facecam_max_area_fraction  # 0.30

        if area_fraction < min_fraction:
            _logger.warning(
                f"Facecam area fraction ({area_fraction:.3f}) is below minimum ({min_fraction}), "
                f"but allowing it anyway"
            )
        if area_fraction > max_fraction:
            _logger.warning(
                f"Facecam area fraction ({area_fraction:.3f}) exceeds maximum ({max_fraction}), "
                f"but allowing it anyway"
            )

        # Get the job to retrieve clips
        job = _get_job(session.clip_batch_id)
        if job is None:
            return jsonify({"error": f"Job not found: {session.clip_batch_id}"}), 404

        # Build clips list for the formatting job
        clips = []
        for clip_data in job.result_clips:
            clips.append({
                "path": clip_data["path"],
                "name": clip_data["name"],
                "resolution": [frame_width, frame_height],
                "start": clip_data.get("start", 0.0),  # Clip start time for subtitle generation
                "end": clip_data.get("end", 0.0),      # Clip end time for subtitle generation
            })

        # Create VerticalFormattingJob
        from pipeline.models import VerticalFormattingJob as _VerticalFormattingJob
        job_id = str(uuid.uuid4())
        formatting_job = _VerticalFormattingJob(
            job_id=job_id,
            session_id=session_id,
            clip_batch_id=session.clip_batch_id,
            facecam_region=facecam_region,
            canvas_layout=session.canvas_layout,
            settings=settings or {},
            clips=clips,
            # Same folder as the job's clips — that is where transcript.json
            # (needed for subtitle burning) was saved.
            output_dir=job.config.output_dir,
            status="queued",
        )

        # Update session with confirmed region and clear undo/redo history
        session.facecam_region = facecam_region
        session.clear_history()
        session.refresh_expiry()

        # Store the formatting job in the module-level dict for progress polling
        with _formatting_jobs_lock:
            _formatting_jobs[job_id] = formatting_job

        # Enqueue the job for background processing
        _formatting_job_queue.put(job_id)

        return jsonify({
            "job_id": job_id,
            "status": "queued",
            "error": None,
        }), 201

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in confirm_placement_endpoint")
        return jsonify({
            "job_id": None,
            "status": None,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/cancel", methods=["POST"])
def cancel_editor_session_endpoint():
    """Cancel an editor session without processing any clips.

    Request JSON:
        {
            "session_id": str           # Active editor session ID
        }

    Response JSON:
        {
            "status": str,              # "cancelled"
            "error": str | null
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if data is None:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")

        if not session_id:
            return jsonify({"error": "session_id is required"}), 400

        # Look up session (allow expired sessions to be "cancelled" gracefully)
        session = _session_store.get_session(session_id)
        if session is None:
            # Session may have already expired — treat as already cancelled
            return jsonify({
                "status": "cancelled",
                "error": None,
            }), 200

        # Clear undo/redo history and delete the session
        session.clear_history()
        _session_store.delete_session(session_id)

        return jsonify({
            "status": "cancelled",
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in cancel_editor_session_endpoint")
        return jsonify({
            "status": None,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/job/<job_id>/cancel", methods=["GET"])
def cancel_formatting_job_endpoint(job_id: str):
    """Cancel a running VerticalFormattingJob.

    Sets the job status to "cancelled" so that the processing loop stops
    before the next clip.  Already-processed clips are preserved.

    URL parameter:
        job_id: UUID of the VerticalFormattingJob to cancel.

    Response JSON:
        {
            "job_id": str,
            "status": str,      # "cancelled" or current status
            "error": str | null
        }
    """
    try:
        with _formatting_jobs_lock:
            formatting_job = _formatting_jobs.get(job_id)

        if formatting_job is None:
            return jsonify({
                "job_id": job_id,
                "status": None,
                "error": f"Formatting job not found: {job_id}",
            }), 404

        # Mark as cancelled — the processing loop checks this flag
        if formatting_job.status in ("queued", "running"):
            formatting_job.status = "cancelled"

        return jsonify({
            "job_id": job_id,
            "status": formatting_job.status,
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in cancel_formatting_job_endpoint")
        return jsonify({
            "job_id": job_id,
            "status": None,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/job/<job_id>/progress", methods=["GET"])
def get_formatting_job_progress(job_id: str):
    """Poll progress of a VerticalFormattingJob.

    Response JSON:
        {
            "job_id": str,
            "status": str,
            "clips_processed": int,
            "clips_total": int,
            "current_clip": str,
            "progress_pct": float,
            "eta_seconds": float,
            "elapsed_seconds": float,
            "errors": list[str],
            "error": str | null
        }
    """
    try:
        with _formatting_jobs_lock:
            formatting_job = _formatting_jobs.get(job_id)

        if formatting_job is None:
            return jsonify({
                "job_id": job_id,
                "status": None,
                "error": f"Formatting job not found: {job_id}",
            }), 404

        return jsonify({
            "job_id": job_id,
            "status": formatting_job.status,
            "clips_processed": formatting_job.clips_processed,
            "clips_total": formatting_job.clips_total,
            "current_clip": formatting_job.current_clip,
            "progress_pct": formatting_job.get_progress_percentage(),
            "eta_seconds": formatting_job.estimate_remaining_time(),
            "elapsed_seconds": formatting_job.get_elapsed_time(),
            "errors": formatting_job.errors,
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in get_formatting_job_progress")
        return jsonify({
            "job_id": job_id,
            "status": None,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/jobs", methods=["GET"])
def list_formatting_jobs():
    """Return all vertical formatting jobs ordered by creation time.
    
    Response JSON:
        [
            {
                "job_id": str,
                "status": str,
                "clips_processed": int,
                "clips_total": int,
                "progress_pct": float,
                "created_at": float,
                "elapsed_seconds": float,
                "eta_seconds": float,
                "type": str,
                "name": str
            },
            ...
        ]
    """
    try:
        with _formatting_jobs_lock:
            jobs_snapshot = list(_formatting_jobs.values())
        
        jobs_snapshot.sort(key=lambda j: j.created_at, reverse=True)
        
        return jsonify([{
            "job_id": j.job_id,
            "status": j.status,
            "clips_processed": j.clips_processed,
            "clips_total": j.clips_total,
            "progress_pct": j.get_progress_percentage(),
            "created_at": j.created_at,
            "elapsed_seconds": j.get_elapsed_time(),
            "eta_seconds": j.estimate_remaining_time(),
            "type": "formatting",
            "name": f"Vertical Formatting ({j.clips_total} clips)",
        } for j in jobs_snapshot]), 200
        
    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in list_formatting_jobs")
        return jsonify({"error": f"Internal error: {str(exc)}"}), 500


@app.route("/api/mini-editor/undo", methods=["POST"])
def undo_adjustment_endpoint():
    """Undo the last facecam region adjustment.

    Pops from undo_history, pushes current region to redo_history,
    and returns the previous facecam_region.

    Request JSON:
        {
            "session_id": str           # Active editor session ID
        }

    Response JSON:
        {
            "facecam_region": {         # Restored previous placement (or null if nothing to undo)
                "x": int,
                "y": int,
                "width": int,
                "height": int,
                "corner": str,
                "confidence": float
            } | null,
            "can_undo": bool,           # True if more undo steps are available
            "can_redo": bool,           # True if redo is available
            "error": str | null
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if data is None:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")

        if not session_id:
            return jsonify({"error": "session_id is required"}), 400

        session = _session_store.get_session(session_id)
        if session is None:
            return jsonify({"error": f"Session not found or expired: {session_id}"}), 404

        # Pop from undo history
        previous_region = session.pop_undo()
        if previous_region is None:
            return jsonify({
                "facecam_region": None,
                "can_undo": False,
                "can_redo": len(session.redo_history) > 0,
                "error": "Nothing to undo",
            }), 400

        # Push current region to redo history
        session.push_redo(session.facecam_region)

        # Restore previous region
        session.facecam_region = previous_region
        session.refresh_expiry()

        return jsonify({
            "facecam_region": {
                "x": previous_region.x,
                "y": previous_region.y,
                "width": previous_region.width,
                "height": previous_region.height,
                "corner": previous_region.corner,
                "confidence": previous_region.confidence,
            },
            "can_undo": len(session.undo_history) > 0,
            "can_redo": len(session.redo_history) > 0,
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in undo_adjustment_endpoint")
        return jsonify({
            "facecam_region": None,
            "can_undo": False,
            "can_redo": False,
            "error": f"Internal error: {str(exc)}",
        }), 500


@app.route("/api/mini-editor/redo", methods=["POST"])
def redo_adjustment_endpoint():
    """Redo the last undone facecam region adjustment.

    Pops from redo_history, pushes current region to undo_history,
    and returns the reapplied facecam_region.

    Request JSON:
        {
            "session_id": str           # Active editor session ID
        }

    Response JSON:
        {
            "facecam_region": {         # Reapplied placement (or null if nothing to redo)
                "x": int,
                "y": int,
                "width": int,
                "height": int,
                "corner": str,
                "confidence": float
            } | null,
            "can_undo": bool,           # True if undo is available
            "can_redo": bool,           # True if more redo steps are available
            "error": str | null
        }
    """
    try:
        data = request.get_json()
    except Exception:
        return jsonify({"error": "Request body must be JSON"}), 400

    try:
        if data is None:
            return jsonify({"error": "Request body must be JSON"}), 400

        session_id = data.get("session_id")

        if not session_id:
            return jsonify({"error": "session_id is required"}), 400

        session = _session_store.get_session(session_id)
        if session is None:
            return jsonify({"error": f"Session not found or expired: {session_id}"}), 404

        # Pop from redo history
        next_region = session.pop_redo()
        if next_region is None:
            return jsonify({
                "facecam_region": None,
                "can_undo": len(session.undo_history) > 0,
                "can_redo": False,
                "error": "Nothing to redo",
            }), 400

        # Push current region to undo history (without clearing redo — we're redoing)
        session.undo_history.append(session.facecam_region)

        # Restore the redo region
        session.facecam_region = next_region
        session.refresh_expiry()

        return jsonify({
            "facecam_region": {
                "x": next_region.x,
                "y": next_region.y,
                "width": next_region.width,
                "height": next_region.height,
                "corner": next_region.corner,
                "confidence": next_region.confidence,
            },
            "can_undo": len(session.undo_history) > 0,
            "can_redo": len(session.redo_history) > 0,
            "error": None,
        }), 200

    except Exception as exc:
        _logger = logging.getLogger(__name__)
        _logger.exception("Error in redo_adjustment_endpoint")
        return jsonify({
            "facecam_region": None,
            "can_undo": False,
            "can_redo": False,
            "error": f"Internal error: {str(exc)}",
        }), 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_timestamp_range(start: float, end: float) -> str:
    """Format a start/end time pair as 'M:SS – M:SS'."""
    def fmt(t: float) -> str:
        m = int(t) // 60
        s = int(t) % 60
        return f"{m}:{s:02d}"
    return f"{fmt(start)} – {fmt(end)}"


def _job_summary(job: Job) -> dict:
    video_name = job.video_title or os.path.basename(job.video_path) or job.source_url
    return {
        "job_id": job.job_id,
        "status": job.status,
        "video_name": video_name,
        "created_at": job.created_at,
        "clip_count": len(job.result_clips),
        "error": job.error,
        "source": job.source,
    }


def _stale_clip_ref(job: Job, clip_index: int) -> bool:
    """True when the request names a clip_id that's no longer at *clip_index*.

    Indexes shift when clips are removed (by a delete or by the maintenance
    loop), so the GUI sends the clip_id it means along with the index.
    """
    wanted = request.args.get("clip_id")
    return bool(wanted) and job.result_clips[clip_index].get("clip_id") != wanted


def _STALE_CLIP_RESPONSE():
    return jsonify({"error": "The clip list changed — refresh and try again"}), 409


def _clip_query(clip: dict, extra: str = "") -> str:
    params = [f"clip_id={clip['clip_id']}"] if clip.get("clip_id") else []
    if extra:
        params.append(extra)
    return ("?" + "&".join(params)) if params else ""


def _job_detail(job: Job) -> dict:
    clips = []
    for i, c in enumerate(job.result_clips):
        has_thumbnail = bool(c.get("thumbnail_path"))
        clips.append({
            "index": i,
            "name": c["name"],
            "path": c["path"],  # Add actual file path for mini-editor
            "download_url": f"/api/jobs/{job.job_id}/clips/{i}/download{_clip_query(c)}",
            "why_chosen": c.get("why_chosen", ""),
            "timestamp_range": c.get("timestamp_range", ""),
            "duration": c.get("duration", ""),
            "score": c.get("score", ""),
            "thumbnail_url": (f"/api/jobs/{job.job_id}/clips/{i}/thumbnail{_clip_query(c)}"
                              if has_thumbnail else None),
            "clip_id": c.get("clip_id", ""),
            "title": c.get("title", ""),
            "review": c.get("review", "unreviewed"),
            "vertical_status": c.get("vertical_status", "none"),
            # The GUI shows a "Shorts" download button when this is set
            "shorts_download_url": (f"/api/jobs/{job.job_id}/clips/{i}/download"
                                    f"{_clip_query(c, 'vertical=1')}"
                                    if c.get("vertical_status") == "done" and c.get("vertical_path")
                                    else None),
            "shorts_name": os.path.basename(c["vertical_path"]) if c.get("vertical_path") else "",
        })
    # Signal to the frontend that vertical formatting is available
    format_to_vertical_available = (
        job.status == JobStatus.DONE and len(job.result_clips) > 0
    )
    return {
        **_job_summary(job),
        "log_lines": job.log_lines,
        "clips": clips,
        "config_options": job.job_config_options,
        "format_to_vertical_available": format_to_vertical_available,
        "source_url": job.source_url,
        "video_title": job.video_title,
        "progress": job.current_progress(),
    }


def _safe_filename(filename: str) -> str:
    """Sanitize an uploaded filename, preserving extension."""
    from pathlib import PurePosixPath
    stem = PurePosixPath(filename).stem
    suffix = PurePosixPath(filename).suffix or ".mp4"
    # Keep only alphanumeric, dash, underscore, dot
    safe_stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem)
    safe_stem = safe_stem[:80] or "video"
    # Prepend timestamp + random tag so two uploads of the same file never
    # share a path (one job's cleanup would delete the other's input).
    ts = int(time.time())
    return f"{ts}_{uuid.uuid4().hex[:6]}_{safe_stem}{suffix}"


def _job_folder_name(video_path: str | Path, job_id: str) -> str:
    """Name of a job's output sub-folder: '<video stem>_<short job id>'."""
    # Drop the "<timestamp>_<tag>_" prefix _safe_filename adds to uploads
    stem = re.sub(r"^\d{10}_[0-9a-f]{6}_", "", Path(video_path).stem)
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)[:60]
    return f"{safe_stem or 'video'}_{job_id[:8]}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    global UPLOADS_DIR, OUTPUT_DIR, DATA_DIR, CLEANUP_UPLOADS, _job_slots

    parser = argparse.ArgumentParser(description="Video Highlight Generator Web Server")
    parser.add_argument("--uploads-dir", default=str(UPLOADS_DIR),
                        help="Directory for uploaded videos (default: ./uploads)")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR),
                        help="Default output directory for clips (default: ./output)")
    parser.add_argument("--data-dir", default=str(DATA_DIR),
                        help="Job history, settings and the VOD cache (default: ./data)")
    parser.add_argument("--port", type=int, default=6800,
                        help="Port to listen on (default: 6800)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="Host to bind to (default: 0.0.0.0)")
    parser.add_argument("--no-cleanup-uploads", action="store_true",
                        help="Keep uploaded videos after job completion (default: delete them)")
    parser.add_argument("--max-concurrent-jobs", type=int, default=MAX_CONCURRENT_JOBS,
                        help="Pipeline jobs allowed to run at once; extra jobs queue "
                             "(default: 1). Logs of parallel jobs may interleave.")
    args = parser.parse_args()

    if args.max_concurrent_jobs < 1:
        parser.error("--max-concurrent-jobs must be at least 1")
    _job_slots = threading.BoundedSemaphore(args.max_concurrent_jobs)

    UPLOADS_DIR = Path(args.uploads_dir)
    OUTPUT_DIR = Path(args.output_dir)
    DATA_DIR = Path(args.data_dir)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    init_store(DATA_DIR)
    swept = vod_cache.sweep_partial_downloads(str(DATA_DIR / "vod_cache"))
    if swept:
        print(f"Removed {swept} interrupted download(s) from the VOD cache")
    _load_jobs_from_store()
    threading.Thread(target=_maintenance_loop, daemon=True, name="maintenance").start()
    threading.Thread(target=uploads.run_forever, daemon=True, name="youtube-uploads").start()
    threading.Thread(target=channel.run_forever, daemon=True, name="channel").start()

    if args.no_cleanup_uploads:
        CLEANUP_UPLOADS = False

    print(f"Video Highlight Generator Web UI")
    print(f"  Listening on: http://{args.host}:{args.port}")
    print(f"  Uploads dir:  {UPLOADS_DIR}")
    print(f"  Output dir:   {OUTPUT_DIR}")
    print(f"  Data dir:     {DATA_DIR}")
    if os.environ.get("VOD2SHORTS_API_TOKEN"):
        print("  Bot API:      enabled")
    print()

    app.run(host=args.host, port=args.port, threaded=True, debug=False)


# Bot API (/api/bot). Built from this module object so it works whether the
# server runs as __main__ or is imported.
from bot_api import create_bot_blueprint  # noqa: E402

from web_api import create_web_blueprint  # noqa: E402

app.register_blueprint(create_bot_blueprint(sys.modules[__name__]))
app.register_blueprint(create_web_blueprint(sys.modules[__name__]))


if __name__ == "__main__":
    main()
