"""Tests for the Discord bot's pure pieces: text formatting, throttling,
reaction mapping and configuration."""

from __future__ import annotations

import pytest

from bot.config import BotConfig
from bot.format import (EditThrottle, cache_text, clip_text, fmt_time, jobs_text,
                        progress_text, review_footer, settings_text)
from bot.reactions import DISCARD, KEEP, review_from_counts


def _job(**kw):
    job = {"job_id": "abcdef12-3456", "status": "running", "error": "",
           "video_title": "Big Stream", "progress": None, "queue_position": 0,
           "created_at": 1000.0, "finished_at": 0.0, "clips": []}
    job.update(kw)
    return job


def test_fmt_time():
    assert fmt_time(639) == "10:39"
    assert fmt_time(5) == "0:05"
    assert fmt_time(3723) == "1:02:03"
    assert fmt_time(684.9) == "11:24"


def test_progress_text_downloading():
    text = progress_text(_job(progress={"stage": 0, "total": 7, "stage_name": "Downloading",
                                        "percentage": 40}), now=1083.0)
    assert "Big Stream" in text
    assert "Downloading" in text and "40%" in text
    assert "▓▓▓▓░░░░░░" in text
    assert "1:23" in text  # elapsed


def test_progress_text_later_stage_shows_step():
    text = progress_text(_job(progress={"stage": 2, "total": 7, "stage_name": "Transcription",
                                        "percentage": 60}), now=1010.0)
    assert "Transcription" in text and "60%" in text and "2/7" in text


def test_progress_text_queued_shows_position():
    text = progress_text(_job(status="queued", queue_position=2), now=1005.0)
    assert "Queued (position 2)" in text


def test_progress_text_failed_shows_error():
    text = progress_text(_job(status="failed", error="Download failed: 403",
                              finished_at=1100.0), now=5000.0)
    assert "Download failed: 403" in text
    assert "1:40" in text  # elapsed stops at finished_at


def test_progress_text_done_and_cancelled():
    done = progress_text(_job(status="done", finished_at=1060.0,
                              clips=[{"clip_id": "a"}, {"clip_id": "b"}]), now=2000.0)
    assert "2 clips" in done
    assert "Cancelled" in progress_text(_job(status="cancelled", finished_at=1001.0), now=2000.0)


def test_progress_text_without_title_uses_link():
    text = progress_text(_job(video_title="", source_url="https://youtu.be/x"), now=1000.0)
    assert "https://youtu.be/x" in text


def test_clip_text_matches_spec_example():
    clip = {"clip_id": "c2", "rank": 2, "start": 639.0, "end": 684.0, "duration": 45.0,
            "score": 0.81, "title": "no way he hit that shot from across the map",
            "reason": "High audio energy — loud or energetic moment"}
    text = clip_text(clip, 5)
    assert text.splitlines()[0] == "🎬 Clip 2 of 5 — 10:39 → 11:24 (45s) · score 0.81"
    assert "**no way he hit that shot from across the map**" in text
    assert "High audio energy" in text


def test_clip_text_without_title_or_reason():
    clip = {"clip_id": "c1", "rank": 1, "start": 0.0, "end": 30.0, "duration": 30.0,
            "score": 0.5, "title": "", "reason": ""}
    assert clip_text(clip, 1) == "🎬 Clip 1 of 1 — 0:00 → 0:30 (30s) · score 0.50"


def test_review_footer_states():
    assert review_footer({"review": "unreviewed"}) == "✅ keep · ❌ discard"
    assert review_footer({"review": "discarded"}) == \
        "❌ Discarded (files deleted in 1h — react ✅ to undo)"
    assert review_footer({"review": "kept", "vertical_status": "queued"}) == \
        "✅ Kept · making the Short…"
    assert review_footer({"review": "kept", "vertical_status": "running"}) == \
        "✅ Kept · making the Short…"
    assert review_footer({"review": "kept", "vertical_status": "done"}) == \
        "✅ Kept · Short ready"
    assert review_footer({"review": "kept", "vertical_status": "failed"}) == \
        "✅ Kept · making the Short failed"
    assert review_footer({"review": "kept", "vertical_status": "none"}) == "✅ Kept"


def test_throttle():
    t = EditThrottle(min_interval=5.0)
    assert t.ready("a", 100.0) is True
    assert t.ready("a", 101.0) is False   # unchanged
    assert t.ready("b", 102.0) is False   # too soon
    assert t.ready("b", 105.0) is True
    assert t.ready("b", 200.0) is False   # unchanged, however late


def test_review_from_counts():
    assert review_from_counts(1, 1) == "kept"
    assert review_from_counts(0, 2) == "discarded"
    assert review_from_counts(0, 0) == "unreviewed"
    assert review_from_counts(2, 0) == "kept"
    assert (KEEP, DISCARD) == ("✅", "❌")


def test_settings_text():
    text = settings_text({"settings": {"top_n": 5, "llm_enabled": False},
                          "descriptions": {"top_n": "Clips per VOD (1–20)"}})
    assert "top_n" in text and "5" in text and "Clips per VOD" in text
    assert "llm_enabled" in text and "false" in text


def test_cache_text():
    text = cache_text({"entries": [{"title": "Big Stream", "url": "u", "size_bytes": 3 * 1024 ** 3,
                                    "downloaded_at": 0.0, "expires_at": 10 * 86400.0}],
                       "total_bytes": 3 * 1024 ** 3}, now=2 * 86400.0)
    assert "Big Stream" in text and "3.0 GB" in text and "8 days left" in text
    assert "Nothing cached" in cache_text({"entries": [], "total_bytes": 0}, now=0.0)


def test_jobs_text():
    text = jobs_text([
        {"job_id": "run-1234567", "status": "running", "video_title": "A", "source_url": "",
         "queue_position": 0, "progress": {"stage": 2, "total": 7, "stage_name": "Transcription",
                                           "percentage": 50}},
        {"job_id": "q-12345678", "status": "queued", "video_title": "", "source_url": "https://x",
         "queue_position": 1, "progress": None},
    ])
    assert "A" in text and "Transcription" in text
    assert "#1" in text and "https://x" in text
    assert "No jobs" in jobs_text([])


def test_config_from_env_reports_missing():
    with pytest.raises(ValueError) as exc:
        BotConfig.from_env({})
    assert "DISCORD_TOKEN" in str(exc.value) and "DISCORD_GUILD_ID" in str(exc.value)
    assert "VOD2SHORTS_API_TOKEN" in str(exc.value)


def test_config_from_env():
    cfg = BotConfig.from_env({"DISCORD_TOKEN": "t", "DISCORD_GUILD_ID": "123",
                              "VOD2SHORTS_API_TOKEN": "k", "DISCORD_CHANNEL_ID": "456"})
    assert cfg == BotConfig(token="t", guild_id=123, api_url="http://app:6800",
                            api_token="k", channel_id=456)
    cfg = BotConfig.from_env({"DISCORD_TOKEN": "t", "DISCORD_GUILD_ID": "123",
                              "VOD2SHORTS_API_TOKEN": "k", "VOD2SHORTS_API_URL": "http://x:1/"})
    assert cfg.api_url == "http://x:1" and cfg.channel_id is None
    with pytest.raises(ValueError, match="DISCORD_GUILD_ID"):
        BotConfig.from_env({"DISCORD_TOKEN": "t", "DISCORD_GUILD_ID": "abc",
                            "VOD2SHORTS_API_TOKEN": "k"})


def test_settings_text_shows_endpoint():
    text = settings_text({"settings": {"llm_enabled": True}, "descriptions": {},
                          "endpoints": {"ollama": "http://192.168.1.50:11434"}})
    assert "Ollama endpoint: http://192.168.1.50:11434" in text
    unset = settings_text({"settings": {}, "descriptions": {}, "endpoints": {"ollama": ""}})
    assert "Ollama endpoint: not set (OLLAMA_HOST in .env)" in unset


def test_settings_text_shows_idle_hands():
    assert "pc:6900" in settings_text({"settings": {}, "endpoints": {"idle_hands": "pc:6900"}})
    assert "IDLE_HANDS_ADDRESS" in settings_text({"settings": {}, "endpoints": {"idle_hands": ""}})


def test_settings_show_where_transcription_runs():
    on = settings_text({"settings": {}, "endpoints": {"whisper": "http://gpu:8000"}})
    assert "Transcription: http://gpu:8000" in on
    assert "WHISPER_URL" in settings_text({"settings": {}, "endpoints": {"whisper": ""}})
