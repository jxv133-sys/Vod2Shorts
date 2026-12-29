"""SQLite persistence for jobs, clips, settings and the VOD cache index.

The web server is the only writer. Everything that must survive a restart
lives here; the in-memory ``Job`` objects keep the live parts (logs, SSE
subscribers, cancel events). One connection is shared by all threads and
guarded by a lock: writes are tiny and infrequent.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from typing import Any

from settings_schema import DEFAULT_SETTINGS, validate_setting

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    rank INTEGER NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS clips_job ON clips(job_id);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS vod_cache (
    key TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

JOB_FIELDS = (
    "id", "source", "source_url", "video_title", "game", "video_path", "status", "error",
    "created_at", "finished_at", "output_dir", "config_options",
    "discord_channel_id", "discord_status_message_id", "clips_posted", "batch_id",
    "report",
)
CACHE_FIELDS = ("key", "url", "path", "title", "height", "size_bytes", "downloaded_at")


class Store:
    def __init__(self, db_path: str) -> None:
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # -- jobs and clips ----------------------------------------------------

    def save_job(self, rec: dict) -> None:
        data = {k: rec.get(k) for k in JOB_FIELDS}
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO jobs (id, created_at, data) VALUES (?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET created_at=excluded.created_at, data=excluded.data",
                (rec["id"], float(rec.get("created_at") or 0.0), json.dumps(data)),
            )

    def save_clips(self, job_id: str, clips: list[dict]) -> None:
        rows = []
        for clip in clips:
            data = {k: v for k, v in clip.items() if k != "why_chosen"}
            rows.append((clip["clip_id"], job_id, int(clip.get("rank") or 0), json.dumps(data)))
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM clips WHERE job_id = ?", (job_id,))
            self._conn.executemany(
                "INSERT OR REPLACE INTO clips (clip_id, job_id, rank, data) VALUES (?, ?, ?, ?)",
                rows,
            )

    def delete_job(self, job_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM clips WHERE job_id = ?", (job_id,))
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def load_jobs(self) -> list[dict]:
        with self._lock:
            job_rows = self._conn.execute(
                "SELECT id, data FROM jobs ORDER BY created_at, id").fetchall()
            clip_rows = self._conn.execute(
                "SELECT job_id, data FROM clips ORDER BY job_id, rank").fetchall()
        clips_by_job: dict[str, list[dict]] = {}
        for job_id, data in clip_rows:
            clips_by_job.setdefault(job_id, []).append(json.loads(data))
        jobs = []
        for job_id, data in job_rows:
            rec = json.loads(data)
            rec["clips"] = clips_by_job.get(job_id, [])
            jobs.append(rec)
        return jobs

    # -- settings ----------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM settings").fetchall()
        settings = dict(DEFAULT_SETTINGS)
        for key, value in rows:
            if key in settings:
                settings[key] = json.loads(value)
        return settings

    def update_settings(self, changes: dict) -> dict[str, Any]:
        """Validate every change first; store all of them or none."""
        validated = {key: validate_setting(key, raw) for key, raw in changes.items()}
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(k, json.dumps(v)) for k, v in validated.items()],
            )
        return self.get_settings()

    # -- small things to remember that aren't settings ---------------------

    def get_value(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set_value(self, key: str, value: Any) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT INTO state (key, value) VALUES (?, ?) "
                               "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                               (key, json.dumps(value)))

    # -- VOD cache index ---------------------------------------------------

    def cache_put(self, rec: dict) -> None:
        data = {k: rec.get(k) for k in CACHE_FIELDS}
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO vod_cache (key, data) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET data=excluded.data",
                (rec["key"], json.dumps(data)),
            )

    def cache_get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT data FROM vod_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def cache_list(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT data FROM vod_cache ORDER BY key").fetchall()
        return [json.loads(r[0]) for r in rows]

    def cache_delete(self, key: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM vod_cache WHERE key = ?", (key,))
