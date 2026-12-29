"""Tests for the SQLite store (store.py) and the settings schema."""

from __future__ import annotations

import threading

import pytest

from settings_schema import DEFAULT_SETTINGS, validate_setting
from store import Store


# ---------------------------------------------------------------------------
# Settings schema
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key,raw,expected", [
    ("top_n", "8", 8),
    ("top_n", 20, 20),
    ("llm_enabled", "yes", True),
    ("llm_enabled", "off", False),
    ("edit_style", " HYPE ", "hype"),
    ("download_quality", "1080", 1080),
    ("language", "EN", "en"),
    ("language", "auto", "auto"),
    ("whisper_model", "Small", "small"),
    ("cache_days", "1", 1),
    ("llm_model", " qwen2.5:3b ", "qwen2.5:3b"),
])
def test_validate_setting_parses_discord_strings(key, raw, expected):
    assert validate_setting(key, raw) == expected


@pytest.mark.parametrize("key,raw", [
    ("top_n", "0"), ("top_n", "21"), ("top_n", "five"),
    ("download_quality", "900"), ("whisper_model", "huge"),
    ("cache_days", "61"), ("cache_days", "0"), ("language", "english"),
    ("llm_enabled", "maybe"), ("llm_model", "  "), ("nope", "1"),
])
def test_validate_setting_rejects(key, raw):
    with pytest.raises(ValueError) as exc:
        validate_setting(key, raw)
    assert str(exc.value)  # a readable message for the Discord user


def test_defaults_match_spec():
    assert DEFAULT_SETTINGS == {
        "top_n": 5, "whisper_model": "base", "language": "auto",
        "llm_enabled": False, "llm_model": "llama3.2:1b", "vision_model": "gemma4:12b",
        "download_quality": 720, "edit_style": "clean", "cache_days": 10, "uploads_per_day": 3,
        "upload_hours": "10-22", "time_zone": "", "upload_privacy": "public",
        "uploads_paused": False,
        "idle_hands": False, "whisper_on_pc": False,
    }


# ---------------------------------------------------------------------------
# Store: settings
# ---------------------------------------------------------------------------

def test_settings_default_and_persist(tmp_path):
    db = str(tmp_path / "v.db")
    assert Store(db).get_settings() == DEFAULT_SETTINGS
    Store(db).update_settings({"top_n": "8"})
    reloaded = Store(db).get_settings()
    assert reloaded["top_n"] == 8
    assert {k: v for k, v in reloaded.items() if k != "top_n"} == \
        {k: v for k, v in DEFAULT_SETTINGS.items() if k != "top_n"}


def test_update_settings_all_or_nothing(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    with pytest.raises(ValueError):
        s.update_settings({"top_n": "8", "cache_days": "0"})
    assert s.get_settings()["top_n"] == 5


# ---------------------------------------------------------------------------
# Store: jobs and clips
# ---------------------------------------------------------------------------

def _job(job_id="job-1", **kw):
    rec = {
        "id": job_id, "source": "discord", "source_url": "https://youtu.be/x",
        "video_title": "My VOD", "game": "Forts", "video_path": "/data/vod_cache/youtube_x.mp4",
        "status": "done", "error": "", "created_at": 100.0, "finished_at": 200.0,
        "output_dir": "/out/My_VOD_job1", "config_options": {"top_n": 5},
        "discord_channel_id": "123", "discord_status_message_id": "456",
        "clips_posted": True, "batch_id": "b1", "report": {"notes": ["n"]},
    }
    rec.update(kw)
    return rec


def _clip(clip_id, rank):
    return {"clip_id": clip_id, "rank": rank, "path": f"/out/clip_{rank}.mp4",
            "start": 10.0 * rank, "end": 10.0 * rank + 30, "score": "0.80",
            "title": "t", "why_chosen": "long report text", "review": "unreviewed",
            "discord_message_id": ""}


def test_job_and_clips_round_trip(tmp_path):
    db = str(tmp_path / "v.db")
    s = Store(db)
    s.save_job(_job())
    s.save_clips("job-1", [_clip("b", 2), _clip("a", 1)])

    jobs = Store(db).load_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    clips = job.pop("clips")
    assert job == _job()
    assert [c["clip_id"] for c in clips] == ["a", "b"]
    assert "why_chosen" not in clips[0]
    expected = _clip("a", 1)
    del expected["why_chosen"]
    assert clips[0] == expected


def test_save_job_upserts(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    s.save_job(_job(status="running"))
    s.save_job(_job(status="done"))
    assert [j["status"] for j in s.load_jobs()] == ["done"]


def test_load_jobs_oldest_first(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    s.save_job(_job("new", created_at=300.0))
    s.save_job(_job("old", created_at=100.0))
    assert [j["id"] for j in s.load_jobs()] == ["old", "new"]


def test_save_clips_replaces(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    s.save_job(_job())
    s.save_clips("job-1", [_clip("a", 1), _clip("b", 2)])
    s.save_clips("job-1", [_clip("b", 2)])
    assert [c["clip_id"] for c in s.load_jobs()[0]["clips"]] == ["b"]


# ---------------------------------------------------------------------------
# Store: VOD cache
# ---------------------------------------------------------------------------

def test_cache_crud(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    rec = {"key": "youtube_x", "url": "https://youtu.be/x", "path": "/c/youtube_x.mp4",
           "title": "X", "height": 720, "size_bytes": 1234, "downloaded_at": 50.0}
    assert s.cache_get("youtube_x") is None
    s.cache_put(rec)
    assert s.cache_get("youtube_x") == rec
    s.cache_put({**rec, "height": 1080})
    assert s.cache_get("youtube_x")["height"] == 1080
    assert s.cache_list() == [{**rec, "height": 1080}]
    s.cache_delete("youtube_x")
    assert s.cache_list() == []


def test_concurrent_writes_from_threads(tmp_path):
    s = Store(str(tmp_path / "v.db"))
    errors: list[Exception] = []

    def worker(n):
        try:
            for i in range(50):
                s.save_job(_job(f"{n}-{i}"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(s.load_jobs()) == 400
