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
    assert sorted(c.name for c in guild_cmds) == ["cache", "cancel", "channel", "clip", "edit", "game", "jobs", "settings", "tags", "upload", "uploads"]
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

    async def send(self, content=None, file=None, view=None):
        msg = FakeMessage(content, file)
        msg.view = view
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
    assert message.content.endswith("✅ Kept · making the Short…")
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
    assert message.content.endswith("✅ Kept · making the Short…")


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

    async def send(self, content, ephemeral=False, view=None):
        self.log.append(("followup", content, ephemeral))
        self.view = view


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


# ---------------------------------------------------------------------------
# Several links, /edit, /tags and message syncing
# ---------------------------------------------------------------------------

class EditApi(FakeApi):
    """Holds one posted clip and marks it changed on every edit, like the server."""

    def __init__(self, message_id="5", **kw):
        super().__init__()
        self.clip = _clip(1, title="Old", description="", hashtags=["#a", "#B"], total=2,
                          discord_message_id=message_id, channel_id="6", **kw)
        self.pending = []

    async def get_clip(self, clip_id):
        if clip_id != "c1":
            raise client_mod.ApiError(404, "Clip not found")
        return dict(self.clip)

    async def edit_clip(self, clip_id, changes):
        self.calls.append(("edit", clip_id, changes))
        self.clip.update(changes)
        self.pending = [{**self.clip, "sync": "s1"}]
        return dict(self.clip)

    async def changed_clips(self):
        return self.pending

    async def mark_synced(self, clip_id, sync):
        self.calls.append(("synced", clip_id, sync))
        self.pending = []


def _editing(monkeypatch, content="old text\nfooter"):
    client = build_client(CFG)
    client.api = EditApi()
    message = FakeMessage(content)
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: FakeChannel(message))
    return client, message


def test_clip_takes_several_links_and_one_bad_one_does_not_stop_the_rest(monkeypatch):
    client = build_client(CFG)
    started = []

    class Api(FakeApi):
        async def create_job(self, url, channel_id, overrides, cached=None):
            if "bad" in url:
                raise client_mod.ApiError(400, "That's a playlist " + "x" * 3000)
            return url

        async def set_job_discord(self, job_id, channel_id, status_message_id):
            pass
    client.api = Api()
    monkeypatch.setattr(client, "start_following", lambda job_id, t: started.append(job_id))
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(
        interaction, "https://y.be/1 https://bad/2  https://y.be/3, https://y.be/1"))
    assert started == ["https://y.be/1", "https://y.be/3"]
    text = log[-1][1]
    assert "playlist" in text and "https://y.be/3" in text and len(text) <= 2000
    assert len(interaction.channel.sent) == 2  # a status message each


def test_clip_refuses_too_many_links():
    client = build_client(CFG)
    client.api = FakeApi()
    interaction, log = _interaction()
    asyncio.run(_command(client, "clip").callback(
        interaction, " ".join(f"https://y.be/{i}" for i in range(11))))
    assert "11 links" in log[-1][1] and "10" in log[-1][1]


def test_edit_opens_a_filled_form_and_saves_it(monkeypatch):
    client, message = _editing(monkeypatch)
    forms = []

    async def go():
        interaction, log = _interaction()

        async def send_modal(modal):
            forms.append(modal)
        interaction.response.send_modal = send_modal
        await _command(client, "edit").callback(interaction, "c1")
        form = forms[0]
        assert form.title_input.default == "Old" and form.hashtags_input.default == "#a #B"
        form.title_input._value, form.description_input._value = "New", "Text"
        form.hashtags_input._value = "#x"
        await form.on_submit(interaction)
        return log
    log = asyncio.run(go())
    assert ("edit", "c1", {"title": "New", "description": "Text", "hashtags": "#x"}) in client.api.calls
    assert "New" in log[-1][1]
    assert "**New**" in message.content and message.content.endswith("✅ keep · ❌ discard")
    assert client.api.calls[-1] == ("synced", "c1", "s1")


def test_edit_unknown_clip():
    client = build_client(CFG)
    client.api = EditApi()
    interaction, log = _interaction()
    asyncio.run(_command(client, "edit").callback(interaction, "typed by hand"))
    assert "pick one from the list" in log[-1][1]


@pytest.mark.parametrize("name,tags,expected", [
    ("add", "#A new thing", ["#a", "#B", "#new", "#thing"]), ("remove", "b", ["#a"])])
def test_tags(monkeypatch, name, tags, expected):
    client, _ = _editing(monkeypatch)
    group = _command(client, "tags")
    command = next(c for c in group.commands if c.name == name)
    interaction, log = _interaction()
    asyncio.run(command.callback(interaction, "c1", tags))
    assert ("edit", "c1", {"hashtags": expected}) in client.api.calls
    assert " ".join(expected) in log[-1][1]


@pytest.mark.parametrize("name,tags,says", [
    ("add", " ".join(f"t{i}" for i in range(14)), "16 hashtags"), ("add", "!!", "at least one"),
    ("remove", "zzz", "doesn't have")])
def test_tags_refusals_change_nothing(monkeypatch, name, tags, says):
    client, _ = _editing(monkeypatch)
    command = next(c for c in _command(client, "tags").commands if c.name == name)
    interaction, log = _interaction()
    asyncio.run(command.callback(interaction, "c1", tags))
    assert says in log[-1][1] and client.api.calls == []


def test_clip_suggestions_stay_inside_a_vods_thread():
    client = build_client(CFG)

    class Api(FakeApi):
        async def all_clips(self):
            return [_clip(1, title="Ace", thread_id="70", video_title="VOD A"),
                    _clip(2, title="Fail", thread_id="71", video_title="VOD B")]
    client.api = Api()
    complete = _command(client, "edit")._params["clip"].autocomplete
    inside = SimpleNamespace(channel_id=71)
    outside = SimpleNamespace(channel_id=1)
    assert [c.value for c in asyncio.run(complete(inside, ""))] == ["c2"]
    assert [c.name for c in asyncio.run(complete(outside, "vod a"))] == ["#1 Ace — VOD A"]


def test_sync_keeps_the_no_preview_note_and_fits_in_a_message(monkeypatch):
    client, message = _editing(monkeypatch, f"x\n{NO_PREVIEW}\nfooter")
    client.api.pending = [{**client.api.clip, "sync": "s2", "description": "d" * 4000,
                           "review": "kept", "vertical_status": "done"}]
    asyncio.run(client.sync_messages())
    assert NO_PREVIEW in message.content and len(message.content) <= 2000
    assert message.content.endswith("✅ Kept · Short ready")


def test_sync_drops_deleted_messages_but_retries_other_errors(monkeypatch):
    client, _ = _editing(monkeypatch)
    response = SimpleNamespace(status=404, reason="x")

    class Broken(FakeChannel):
        error = discord.NotFound(response, "gone")

        async def fetch_message(self, message_id):
            raise self.error
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: Broken())
    client.api.pending = [{**client.api.clip, "sync": "s"}]
    asyncio.run(client.sync_messages())
    assert client.api.calls == [("synced", "c1", "s")]
    Broken.error = discord.Forbidden(SimpleNamespace(status=403, reason="x"), "no")
    client.api.pending = [{**client.api.clip, "sync": "s"}]
    asyncio.run(client.sync_messages())
    assert len(client.api.calls) == 1


# ---------------------------------------------------------------------------
# YouTube uploads
# ---------------------------------------------------------------------------

def _button_id(view):
    return view.children[0].custom_id


def test_clip_posts_have_an_upload_button_that_queues():
    client = build_client(CFG)
    client.api = FakeApi(previews={"c1": b"mp4"})
    channel = FakeChannel()
    asyncio.run(client._post_clips(_job("done", [_clip(1), _clip(2)]), channel))
    assert [_button_id(m.view) for m in channel.sent] == ["upload:c1", "upload:c2"]

    async def upload(clip_id):
        return {"clip_id": clip_id, "title": "Big win", "upload": {"status": "queued", "at": 1.0}}

    async def nothing():
        return []
    client.api.upload, client.api.changed_clips = upload, nothing
    log = []
    interaction = SimpleNamespace(guild_id=CFG.guild_id, client=client, response=FakeResponse(log),
                                  followup=FakeFollowup(log))
    match = client_mod.ClipButton.__discord_ui_compiled_template__.fullmatch("upload:c1")

    async def press():
        button = await client_mod.ClipButton.from_custom_id(interaction, None, match)
        await button.callback(interaction)
    asyncio.run(press())
    assert "Big win" in log[-1][1] and _button_id(interaction.followup.view) == "unupload:c1"
    interaction.guild_id, before = 999, len(log)
    asyncio.run(press())
    assert len(log) == before  # another server


def test_an_upload_is_announced_once(monkeypatch):
    client = build_client(CFG)
    message = FakeMessage("🎬 Clip 1 of 1\n📤 Uploading to YouTube…")
    channel = FakeChannel(message)
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: channel)
    clip = _clip(1, title="Big win", review="kept", total=1, sync="s", channel_id="6", discord_message_id="5",
                 upload={"status": "done", "url": "https://youtu.be/x", "note": ""})

    async def changed():
        return [clip]

    async def synced(clip_id, sync):
        pass
    client.api = FakeApi()
    client.api.changed_clips, client.api.mark_synced = changed, synced
    asyncio.run(client.sync_messages())
    asyncio.run(client.sync_messages())
    assert message.content.endswith("https://youtu.be/x")
    assert [m.content for m in channel.sent] == ["**Big win**\n📺 On YouTube: https://youtu.be/x"]


# ---------------------------------------------------------------------------
# The channel that's clipped by itself
# ---------------------------------------------------------------------------

def test_the_channels_jobs_are_followed_in_their_own_thread(monkeypatch):
    client = build_client(CFG)
    home, thread = FakeChannel(), SimpleNamespace(id=888)

    async def create_thread(name, auto_archive_duration):
        return thread
    send = home.send

    async def send_with_threads(content=None, **kw):
        message = await send(content, **kw)
        message.create_thread = create_thread
        return message
    home.send, home.get_partial_message = send_with_threads, lambda mid: f"status {mid}"
    monkeypatch.setattr(client, "get_partial_messageable", lambda cid: home)
    mine = _job("queued", source="channel", discord_channel_id="6")
    client.api, started, saved = FakeApi(), [], []

    async def following():
        return [mine, _job("queued", job_id="job-2", source="discord", discord_channel_id="6")]

    async def set_job_discord(*ids):
        saved.append(ids)
    client.api.following, client.api.set_job_discord = following, set_job_discord
    monkeypatch.setattr(client, "start_following", started.append)
    asyncio.run(client.follow_channel())
    assert started == ["job-1"]      # /clip follows its own jobs

    targets = asyncio.run(client._targets(mine))
    assert targets.clips is thread and saved == [("job-1", "888", str(home.sent[0].id))]


def test_channel_set_posts_in_the_channel_it_was_run_in():
    client = build_client(CFG)
    asked = []

    async def set_channel(*args):
        asked.append(args)
        return {"url": "https://www.youtube.com/@jay", "name": "Jay", "total": 40, "done": 3, "failed": 1,
                "next": "Forts", "note": "The last VOD failed", "discord": True}
    client.api = SimpleNamespace(set_channel=set_channel)
    group = _command(client, "channel")
    interaction, _ = _interaction()
    interaction.channel_id = 6
    asyncio.run(group.get_command("set").callback(interaction, "@jay", 10))
    assert asked == [("@jay", 10, "6")]


def test_channel_text():
    from bot.format import channel_text
    assert "/channel set" in channel_text({"url": ""})
    text = channel_text({"url": "u", "name": "Jay", "total": 40, "done": 3, "failed": 0, "next": "", "note": "", "discord": False})
    assert "3 of 40" in text and "web page" in text
