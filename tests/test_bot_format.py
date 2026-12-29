"""Tests for the Discord bot's pure pieces: text formatting, throttling,
reaction mapping and configuration."""

from __future__ import annotations

import pytest

from bot.config import BotConfig
from bot import cards
from bot.format import EditThrottle, bar, fmt_length, fmt_time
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


# -- cards ---------------------------------------------------------------------

def _fields(embed):
    return {f.name: f.value for f in embed.fields}


def test_bar_and_lengths():
    assert bar(40) == "▰▰▰▰▱▱▱▱▱▱" and bar(250, 4) == "▰▰▰▰"
    assert (fmt_length(20), fmt_length(4000)) == ("1 min", "1 h 7 min")


def test_a_running_vod_shows_where_it_is():
    embed = cards.job_card(_job(
        progress={"stage": 2, "total": 7, "stage_name": "Transcription", "percentage": 50}, left=1500, length=7260,
        source_url="https://youtu.be/x", cover="https://i.ytimg.com/vi/x/mqdefault.jpg", notes=["No model could look"],
        moments={"checked": 9, "kept": 4, "dropped": 5}, game="Forts", source="channel"))
    assert embed.title == "Big Stream" and embed.url == "https://youtu.be/x" and embed.thumbnail.url
    assert "Writing down what's said" in embed.description and "50%" in embed.description
    assert "✅ Audio  ▶️ Transcribe  ▫️ Score" in embed.description
    fields = _fields(embed)
    assert fields["Time left"] == "About 25 min" and fields["Added"] == "<t:1000:R>"
    assert fields["Moments"] == "4 good, 5 dropped" and "No model" in fields["Good to know"]
    assert embed.footer.text == "From your channel"


@pytest.mark.parametrize("job, says", [
    (dict(status="queued", queue_position=2), "number 2 in line"),
    (dict(status="queued", queue_position=1), "Up next"),
    (dict(progress={"stage": 1, "stage_name": "x", "percentage": 9}, waiting="Waiting for the PC"), "Waiting for the PC"),
    (dict(progress={"stage": 0, "stage_name": "Download failed, trying again", "percentage": 9}), "trying again"),
    (dict(progress={"stage": 6, "stage_name": "x", "percentage": 9}, doing=["edit", 1, 5]), "Editing clip 2 of 5"),
    (dict(progress=None), "Starting"),
    (dict(cancelling=True), "Cancelling"),
    (dict(status="done", clips=[{}, {}], finished_at=1060.0), "2 clips ready"),
    (dict(status="done", clips=[{}]), "1 clip ready"),
    (dict(status="done"), "no highlights"),
    (dict(status="failed", error="Download failed: 403"), "Download failed: 403"),
    (dict(status="cancelled"), "Cancelled"), (dict(status="expired"), "Expired")])
def test_every_state_of_a_vod(job, says):
    assert says in cards.job_card(_job(**job)).description


def test_a_vod_without_a_title_goes_by_its_link():
    assert cards.job_card(_job(video_title="", source_url="https://youtu.be/x")).title == "https://youtu.be/x"


def test_clip_card():
    clip = {"clip_id": "c2", "rank": 2, "start": 639.0, "end": 684.0, "duration": 45.0, "score": 0.81,
            "title": "no way", "description": "He did it", "hashtags": ["#a", "#b"], "reason": "Loud\nmoment"}
    embed = cards.clip_card(clip, 5, "a note")
    assert (embed.title, embed.description) == ("no way", "He did it\n\n#a #b\n\na note")
    fields = _fields(embed)
    assert fields["Score"].endswith("8.1/10") and fields["Length"] == "45 s" and fields["In the VOD"] == "10:39 – 11:24"
    assert fields["Why this one"] == "Loud moment" and embed.footer.text == "Clip 2 of 5"
    assert cards.clip_card({"clip_id": "c", "rank": 1}, 1).title == "Clip 1"


def test_clip_card_status():
    def status(**kw):
        return cards.clip_status(kw)
    assert "Keep or discard" in status(review="unreviewed")
    assert "press Keep to undo" in status(review="discarded")
    assert status(review="kept", vertical_status="running") == "✅ Kept, making the Short…"
    assert status(review="kept", vertical_status="done") == "✅ Kept, Short ready"
    assert status(review="kept", vertical_status="none") == "✅ Kept"


def test_the_longest_texts_still_fit_in_a_card():
    long = "*x_" * 5000
    clip = {"clip_id": "c", "rank": 1, "title": long, "description": long, "hashtags": [long], "reason": long,
            "upload": {"status": "failed", "error": long}}
    jobs = [_job(video_title=long, waiting=long, progress={"stage": 1}) for _ in range(40)]
    settings = {"settings": {f"k{i}": long for i in range(16)}}
    videos = [{"id": str(i), "title": long} for i in range(5)]
    for embed in (cards.clip_card(clip, 1), cards.job_card(_job(status="failed", error=long, notes=[long] * 9)),
                  cards.jobs_card(jobs), cards.settings_card(settings), cards.answer(long),
                  cards.uploads_card({"clips": [{"title": long, "upload": {"status": "queued"}}] * 40}),
                  cards.downloads_card({"entries": [{"title": long}] * 40}),
                  cards.home_card(jobs, {"url": "https://u", "name": long, "running": long}, None),
                  cards.channel_card({"url": "https://u", "name": long, "up_next": videos, "left": 50, "note": long})):
        assert len(embed) <= 6000 and len(embed.title or "") <= 256 and len(embed.description or "") <= 4096
        assert all(len(f.value) <= 1024 for f in embed.fields)
        assert len(cards.plain(embed)) <= 2000


def test_titles_are_not_taken_for_formatting():
    assert r"\*\*win\*\*" in cards.jobs_card([_job(video_title="**win**")]).description


def test_channel_card():
    assert "No channel" in cards.channel_card({"url": ""}).description
    channel = {"url": "https://u", "name": "Jay", "total": 40, "done": 3, "failed": 1, "left": 36, "running": "Forts",
               "up_next": [{"id": "a", "title": "Lava"}, {"id": "b", "title": "Ice"}], "discord": False}
    embed = cards.channel_card(channel)
    assert "3 of 40 VODs, 1 failed" in embed.description and "Clipping **Forts**" in embed.description
    assert "Lava" in _fields(embed)["Up next"] and "34 more" in _fields(embed)["Up next"]
    assert "web page" in _fields(embed)["Clips aren't posted here"]
    assert "Pausing when **Forts** is done" in cards.channel_card({**channel, "paused": True}).description
    assert "Stopping **Forts**" in cards.channel_card({**channel, "paused": True, "stopping": True}).description


def test_settings_card_has_every_setting():
    from settings_schema import DEFAULT_SETTINGS
    embed = cards.settings_card({"settings": {**DEFAULT_SETTINGS, "brand_new": 5}, "endpoints": {"ollama": "http://pc"}})
    text = "\n".join(_fields(embed).values())
    assert all(f"`{key}`" in text for key in [*DEFAULT_SETTINGS, "brand_new"]) and "http://pc" in text
    assert "`llm_enabled` **off**" in text and "`time_zone` **not set**" in text


def test_downloads_card():
    embed = cards.downloads_card({"entries": [{"title": "Big Stream", "size_bytes": 3 * 1024 ** 3,
                                               "expires_at": 10 * 86400.0}], "total_bytes": 3 * 1024 ** 3}, now=2 * 86400.0)
    assert "Big Stream" in embed.description and "3.0 GB, 8 days left" in embed.description
    assert "No VODs" in cards.downloads_card({}).description


def test_settings_card_shows_the_addresses_or_how_to_set_them():
    def addresses(**ends):
        return _fields(cards.settings_card({"settings": {}, "endpoints": ends}))["Addresses"]
    assert addresses(ollama="http://pc:11434", whisper="http://gpu:8000", idle_hands="pc:6900") == \
        "Ollama: http://pc:11434\nTranscription: http://gpu:8000\nIdle Hands: pc:6900"
    unset = addresses(ollama="", whisper="", idle_hands="")
    assert all(name in unset for name in ("OLLAMA_HOST", "WHISPER_URL", "IDLE_HANDS_ADDRESS"))
