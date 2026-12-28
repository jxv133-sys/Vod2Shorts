"""Remembers slow answers (the LLM's, pieces of transcript) for the next run.

Everything that decides an answer is part of its key, so a changed prompt,
model or audio asks again. Losing the file costs time, nothing else: every
problem with it is treated as "not remembered".
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import time
from contextlib import closing

from config import Config

logger = logging.getLogger(__name__)

KEEP_DAYS = 30             # since an answer was last used
enabled = True             # tests turn it off, so faked answers don't stay


def _key(parts: tuple) -> str:
    digest = hashlib.sha256()
    for part in parts:
        data = part if isinstance(part, bytes) else str(part).encode("utf-8", "replace")
        digest.update(f"{len(data)}:".encode() + data)
    return digest.hexdigest()


def _open(config: Config) -> sqlite3.Connection:
    os.makedirs(config.cache_dir, exist_ok=True)
    db = sqlite3.connect(os.path.join(config.cache_dir, "answers.db"), timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT, used_at REAL)")
    return db


def recall(config: Config, *parts):
    """The answer saved for *parts*, or None."""
    if not (enabled and config.use_cache):
        return None
    try:
        with closing(_open(config)) as db, db:
            row = db.execute("SELECT value FROM answers WHERE key = ?", (_key(parts),)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE answers SET used_at = ? WHERE key = ?", (time.time(), _key(parts)))
            return json.loads(row[0])
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning("[Cache] Couldn't read saved answers: %s", exc)
        return None


def remember(config: Config, answer, *parts) -> None:
    """Save *answer* (anything JSON can hold) for *parts*, and drop old ones."""
    if not (enabled and config.use_cache):
        return
    now = time.time()
    try:
        with closing(_open(config)) as db, db:
            db.execute("INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                       (_key(parts), json.dumps(answer, ensure_ascii=False), now))
            db.execute("DELETE FROM answers WHERE used_at < ?", (now - KEEP_DAYS * 86400,))
    except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
        logger.warning("[Cache] Couldn't save an answer: %s", exc)
