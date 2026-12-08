"""The Discord client is wired up as the spec says, without connecting."""

from __future__ import annotations

import discord

from bot.client import build_client
from bot.config import BotConfig

CFG = BotConfig(token="t", guild_id=1234, api_url="http://app:6800", api_token="k",
                channel_id=None)


def test_build_client_registers_commands_for_guild_only():
    client = build_client(CFG)
    guild_cmds = client.tree.get_commands(guild=discord.Object(CFG.guild_id))
    assert sorted(c.name for c in guild_cmds) == ["cache", "cancel", "clip", "jobs", "settings"]
    assert client.tree.get_commands() == []

    settings = next(c for c in guild_cmds if c.name == "settings")
    assert sorted(c.name for c in settings.commands) == ["set", "show"]
    clip = next(c for c in guild_cmds if c.name == "clip")
    assert [p.name for p in clip.parameters] == ["link", "cached", "clips", "quality", "llm"]
    assert [p.required for p in clip.parameters] == [False, False, False, False, False]


def test_intents_are_minimal():
    client = build_client(CFG)
    assert client.intents.value == discord.Intents(guilds=True, guild_reactions=True).value


# ---------------------------------------------------------------------------
# Behaviour with fake Discord objects and a fake API
# ---------------------------------------------------------------------------

import asyncio  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from bot import client as client_mod  # noqa: E402
from bot.client import Targets  # noqa: E402
from bot.format import NO_PREVIEW  # noqa: E402


class FakeMessage:
    _next_id = 1000

    def __init__(self, content="", file=None, reactions=None):
        FakeMessage._next_id += 1
        self.id = FakeMessage._next_id
        self.content = content
        self.file = file
        self.reactions = reactions or []
        self.added, self.removed, self.edits = [], [], []

    async def add_reaction(self, emoji):
        self.added.append(emoji)

    async def remove_reaction(self, emoji, member):
        self.removed.append((emoji, member.id))

    async def edit(self, content=None):
        self.edits.append(content)
        self.content = content


class FakeChannel:
    def __init__(self, message=None):
        self.sent = []
        self.message = message

    async def send(self, content=None, file=None):
        msg = FakeMessage(content, file)
        self.sent.append(msg)
        return msg

    async def fetch_message(self, message_id):
        return self.message


class FakeReaction:
    def __init__(self, emoji, user_ids, me=True):
        self.emoji = emoji
        self._users = user_ids
        self.me = me
        self.count = len(user_ids) + (1 if me else 0)

    def users(self):
        async def gen():
            for uid in self._users:
                yield SimpleNamespace(id=uid)
        return gen()


class FakeApi:
    def __init__(self, jobs=None, previews=None, found=None):
        self.jobs = list(jobs or [])  # returned in turn by get_job
        self.previews = previews or {}
        self.found = found
        self.calls = []

    async def get_job(self, job_id):
        return self.jobs.pop(0) if len(self.jobs) > 1 else self.jobs[0]

    async def preview(self, clip_id, max_bytes):
        self.calls.append(("preview", clip_id, max_bytes))
        return self.previews.get(clip_id)

    async def set_clip_message(self, clip_id, message_id):
        self.calls.append(("set_clip_message", clip_id, message_id))

    async def mark_posted(self, job_id):
        self.calls.append(("mark_posted", job_id))

    async def clip_for_message(self, message_id):
        return self.found

    async def posted_clips(self):
        return self.posted

    async def review(self, clip_id, review):
        self.calls.append(("review", clip_id, review))
        return {"clip_id": clip_id, "review": review,
                "vertical_status": "queued" if review == "kept" else "none"}


def _clip(rank, **kw):
    clip = {"clip_id": f"c{rank}", "rank": rank, "start": 0.0, "end": 30.0, "duration": 30.0,
            "score": 0.5, "title": "", "reason": "", "review": "unreviewed",
            "vertical_status": "none", "discord_message_id": ""}
    clip.update(kw)
    return clip


def _job(status, clips=(), **kw):
    job = {"job_id": "job-1", "status": status, "error": "", "video_title": "Big Stream",
           "source_url": "", "progress": None, "queue_position": 0, "created_at": 0.0,
           "finished_at": 10.0, "clips": list(clips), "clips_posted": False}
    job.update(kw)
    return job


def test_clips_posted_in_rank_order_and_too_big_ones_as_text():
    client = build_client(CFG)
    client.api = FakeApi(previews={"c2": b"mp4 bytes"})  # c1 has no preview (413)
    channel = FakeChannel()
    clips = [_clip(2), _clip(1), _clip(3, discord_message_id="99")]  # c3 already posted

    asyncio.run(client._post_clips(_job("done", clips), channel))

    first, second = channel.sent
    assert first.content.startswith("🎬 Clip 1 of 3")
    assert NO_PREVIEW in first.content and first.file is None
    assert first.content.endswith("✅ keep · ❌ discard")
    assert second.content.startswith("🎬 Clip 2 of 3") and second.file is not None
    assert first.added == ["✅", "❌"] and second.added == ["✅", "❌"]
    assert ("set_clip_message", "c1", str(first.id)) in client.api.calls
    assert ("set_clip_message", "c2", str(second.id)) in client.api.calls
    # The preview limit leaves headroom under Discord's default upload limit
    assert client.api.calls[0][2] == 10 * 1024 * 1024 - 512 * 1024


def test_follow_posts_clips_when_done_then_marks_posted(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_SECONDS", 0)
    client = build_client(CFG)
    client.api = FakeApi(jobs=[
        _job("running", progress={"stage": 2, "total": 7, "stage_name": "Transcription",
                                  "percentage": 50}),
        _job("done", [_clip(1)]),
    ])
    status, channel = FakeMessage(), FakeChannel()

    asyncio.run(client._follow("job-1", Targets(status, channel, None)))

    assert "Transcription" in status.edits[0]
    assert "Done" in status.edits[-1]  # final state is never throttled away
    assert len(channel.sent) == 1
    assert client.api.calls[-1] == ("mark_posted", "job-1")


def test_follow_failed_job_shows_error_and_posts_nothing(monkeypatch):
    monkeypatch.setattr(client_mod, "POLL_SECONDS", 0)
    client = build_client(CFG)
    client.api = FakeApi(jobs=[_job("failed", error="Server restarted while this job was running")])
    status, channel = FakeMessage(), FakeChannel()

    asyncio.run(client._follow("job-1", Targets(status, channel, None)))

    assert "Server restarted while this job was running" in status.edits[-1]
    assert channel.sent == []
    assert client.api.calls == [("mark_posted", "job-1")]


def _reaction_setup(monkeypatch, reactions, current_review="unreviewed"):
    client = build_client(CFG)
    message = FakeMessage("🎬 Clip 1 of 1 — 0:00 → 0:30 (30s) · score 0.50\n✅ keep · ❌ discard",
                          reactions=reactions)
    client.api = FakeApi(found={"job_id": "job-1", "clip_id": "c1", "review": current_review})
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: FakeChannel(message))
    watched = []
    monkeypatch.setattr(client, "_watch_vertical", lambda *a: watched.append(a))
    return client, message, watched


def _payload(user_id, emoji, guild_id=CFG.guild_id):
    return SimpleNamespace(guild_id=guild_id, user_id=user_id, message_id=5, channel_id=6,
                           emoji=emoji)


def test_switching_from_discard_to_keep(monkeypatch):
    # User 7 had ❌ and now adds ✅
    client, message, watched = _reaction_setup(
        monkeypatch, [FakeReaction("✅", [7]), FakeReaction("❌", [7])], "discarded")

    asyncio.run(client._on_reaction(_payload(7, "✅"), added=True))

    assert ("review", "c1", "kept") in client.api.calls
    assert message.removed == [("❌", 7)]
    assert message.content.endswith("✅ Kept · vertical rendering…")
    assert watched  # footer updates once the vertical is ready


def test_switching_from_keep_to_discard(monkeypatch):
    client, message, _ = _reaction_setup(
        monkeypatch, [FakeReaction("✅", [7]), FakeReaction("❌", [7])], "kept")

    asyncio.run(client._on_reaction(_payload(7, "❌"), added=True))

    assert ("review", "c1", "discarded") in client.api.calls
    assert message.content.endswith("❌ Discarded (files deleted in 1h — react ✅ to undo)")


def test_keep_by_one_user_beats_discard_by_another(monkeypatch):
    client, message, _ = _reaction_setup(
        monkeypatch, [FakeReaction("✅", [7]), FakeReaction("❌", [8])], "kept")

    asyncio.run(client._on_reaction(_payload(8, "❌"), added=True))

    assert not any(c[0] == "review" for c in client.api.calls)  # stays kept
    assert message.removed == [] and message.edits == []


def test_removing_last_keep_leaves_discard(monkeypatch):
    client, message, _ = _reaction_setup(
        monkeypatch, [FakeReaction("✅", []), FakeReaction("❌", [8])], "kept")

    asyncio.run(client._on_reaction(_payload(7, "✅"), added=False))

    assert ("review", "c1", "discarded") in client.api.calls


@pytest.mark.parametrize("payload", [
    _payload(7, "✅", guild_id=999),  # another server
    _payload(7, "👍"),               # not a review emoji
])
def test_ignored_reactions(monkeypatch, payload):
    client, message, _ = _reaction_setup(monkeypatch, [FakeReaction("✅", [7])])
    asyncio.run(client._on_reaction(payload, added=True))
    assert client.api.calls == [] and message.edits == []


def test_bot_never_pings_anyone():
    client = build_client(CFG)
    mentions = client.allowed_mentions
    assert mentions is not None
    assert (mentions.everyone, mentions.users, mentions.roles) == (False, False, False)


def _reconcile_setup(monkeypatch, reactions, review):
    client = build_client(CFG)
    message = FakeMessage("🎬 Clip 1 of 1 — 0:00 → 0:30 (30s) · score 0.50\n✅ keep · ❌ discard",
                          reactions=reactions)
    client.api = FakeApi()
    client.api.posted = [{"clip_id": "c1", "job_id": "job-1", "message_id": "5",
                          "channel_id": "6", "review": review}]
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: FakeChannel(message))
    monkeypatch.setattr(client, "_watch_vertical", lambda *a: None)
    return client, message


def test_reconcile_applies_reactions_made_while_away(monkeypatch):
    client, message = _reconcile_setup(monkeypatch, [FakeReaction("✅", [7]),
                                                     FakeReaction("❌", [])], "unreviewed")
    asyncio.run(client.reconcile_reviews())
    assert ("review", "c1", "kept") in client.api.calls
    assert message.content.endswith("✅ Kept · vertical rendering…")


def test_reconcile_leaves_matching_reviews_alone(monkeypatch):
    client, message = _reconcile_setup(monkeypatch, [FakeReaction("✅", []),
                                                     FakeReaction("❌", [8])], "discarded")
    asyncio.run(client.reconcile_reviews())
    assert client.api.calls == [] and message.edits == []


# ---------------------------------------------------------------------------
# Replies are visible to everyone in the channel
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, log):
        self.log = log

    async def defer(self, ephemeral=False, thinking=False):
        self.log.append(("defer", ephemeral))

    async def send_message(self, content, ephemeral=False):
        self.log.append(("send_message", content, ephemeral))

    def is_done(self):
        return any(entry[0] == "defer" for entry in self.log)


class FakeFollowup:
    def __init__(self, log):
        self.log = log

    async def send(self, content, ephemeral=False):
        self.log.append(("followup", content, ephemeral))


class FakeThreadingChannel(FakeChannel):
    id = 555
    mention = "<#555>"

    def get_partial_message(self, message_id):
        return FakeMessage()


def _interaction(channel=None):
    log = []
    return SimpleNamespace(response=FakeResponse(log), followup=FakeFollowup(log),
                           channel=channel or FakeThreadingChannel(), guild_id=CFG.guild_id,
                           user=SimpleNamespace(mention="<@42>")), log


def _command(client, name):
    return next(c for c in client.tree.get_commands(guild=discord.Object(CFG.guild_id))
                if c.name == name)


def _all_public(log):
    return all(entry[-1] is False for entry in log)


def test_info_command_replies_are_public():
    client = build_client(CFG)

    class Api(FakeApi):
        async def queue(self):
            return []
    client.api = Api()
    interaction, log = _interaction()
    asyncio.run(_command(client, "jobs").callback(interaction))
    assert log[-1][0] == "followup" and "No jobs" in log[-1][1]
    assert _all_public(log)


def test_clip_rejection_is_public():
    client = build_client(CFG)

    class Api(FakeApi):
        async def create_job(self, url, channel_id, overrides, cached=None):
            raise client_mod.ApiError(400, "That's a playlist — send one video")
    client.api = Api()
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(interaction, "https://youtube.com/playlist?list=x"))
    assert "playlist" in log[-1][1]
    assert _all_public(log)


def test_clip_start_is_announced_publicly(monkeypatch):
    client = build_client(CFG)

    class Api(FakeApi):
        async def create_job(self, url, channel_id, overrides, cached=None):
            return "job-9"

        async def set_job_discord(self, job_id, channel_id, status_message_id):
            pass
    client.api = Api()
    monkeypatch.setattr(client, "start_following", lambda *a: None)
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(interaction, "https://youtu.be/abc"))
    text = log[-1][1]
    assert "<@42>" in text and "https://youtu.be/abc" in text
    assert _all_public(log)


def test_clip_in_wrong_channel_answer_is_public():
    cfg = BotConfig(token="t", guild_id=1234, api_url="http://app:6800", api_token="k",
                    channel_id=999)
    client = build_client(cfg)
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(interaction, "https://youtu.be/abc"))
    assert "<#999>" in log[-1][1]
    assert _all_public(log)


def test_clip_from_cached_vod(monkeypatch):
    client = build_client(CFG)
    seen = {}

    class Api(FakeApi):
        async def create_job(self, url, channel_id, overrides, cached=None):
            seen.update(url=url, cached=cached)
            return "job-9"

        async def set_job_discord(self, job_id, channel_id, status_message_id):
            pass
    client.api = Api()
    monkeypatch.setattr(client, "start_following", lambda *a: None)
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(interaction, cached="youtube_abc"))
    assert seen == {"url": "", "cached": "youtube_abc"}
    assert "started a job" in log[-1][1]


def test_clip_needs_link_or_cached():
    client = build_client(CFG)
    client.api = FakeApi()
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(interaction))
    assert "link" in log[-1][1] and "cached" in log[-1][1]
    assert _all_public(log)


def test_cached_autocomplete_lists_downloaded_vods():
    client = build_client(CFG)

    class Api(FakeApi):
        async def cache(self):
            return {"entries": [
                {"key": "youtube_abc", "title": "Big Stream", "size_bytes": 3 * 1024 ** 3,
                 "downloaded_at": 0.0, "expires_at": 0.0, "url": ""},
                {"key": "twitchvod_v9", "title": "Other", "size_bytes": 1,
                 "downloaded_at": 0.0, "expires_at": 0.0, "url": ""}],
                "total_bytes": 0}
    client.api = Api()
    command = _command(client, "clip")
    interaction, _ = _interaction()
    choices = asyncio.run(command._params["cached"].autocomplete(interaction, "big"))
    assert [(c.name, c.value) for c in choices] == [("Big Stream (3.0 GB)", "youtube_abc")]
