"""Buttons, menus and forms: the bot's pages, and what sits under a VOD or a clip.

What a button does is written in its id, so all of them keep working after the
bot restarts, on old messages too.
"""

from __future__ import annotations

import asyncio

import discord

from bot import cards
from bot.api import ApiError
from bot.format import ACTIVE, fmt_size, job_name, shorten
from clip_text import MAX_DESCRIPTION, MAX_HASHTAGS, MAX_TITLE

Style = discord.ButtonStyle
PAGES = (("home", "Menu", "🏠"), ("jobs", "VODs", "📋"), ("channel", "Channel", "📺"),
         ("uploads", "Uploads", "📤"), ("settings", "Settings", "⚙️"))
MOST_OPTIONS = 25       # in one menu, says Discord


# -- buttons and menus ----------------------------------------------------------------

class Press(discord.ui.DynamicItem[discord.ui.Button],
            template=r"panel:(?P<page>[a-z]+):(?P<action>[a-z_]+):(?P<arg>[\w-]{0,70})"):
    """A button of a page."""

    def __init__(self, page: str, action: str, arg: str = "", label: str = "", emoji: str | None = None,
                 style: Style = Style.secondary, row: int | None = None, disabled: bool = False) -> None:
        super().__init__(discord.ui.Button(label=label or action, emoji=emoji, style=style, disabled=disabled, row=row,
                                           custom_id=f"panel:{page}:{action}:{arg}"))
        self.page, self.action, self.arg = page, action, arg

    @classmethod
    async def from_custom_id(cls, interaction, item, match) -> "Press":
        return cls(match["page"], match["action"], match["arg"])

    async def callback(self, interaction: discord.Interaction) -> None:
        await act(interaction, self.page, self.action, self.arg)


class Pick(discord.ui.DynamicItem[discord.ui.Select],
           template=r"menu:(?P<page>[a-z]+):(?P<action>[a-z_]+):(?P<arg>\w{0,40})"):
    """A menu of a page; what's picked goes after *arg*."""

    def __init__(self, page: str, action: str, arg: str = "", hint: str = "",
                 options: list[discord.SelectOption] | None = None, row: int | None = None) -> None:
        super().__init__(discord.ui.Select(placeholder=hint or None, row=row, custom_id=f"menu:{page}:{action}:{arg}",
                                           options=(options or [discord.SelectOption(label="-")])[:MOST_OPTIONS]))
        self.page, self.action, self.arg = page, action, arg

    @classmethod
    async def from_custom_id(cls, interaction, item, match) -> "Pick":
        return cls(match["page"], match["action"], match["arg"])

    async def callback(self, interaction: discord.Interaction) -> None:
        picked = interaction.data["values"][0]
        await act(interaction, self.page, self.action, f"{self.arg}={picked}" if self.arg else picked)


class ClipButton(discord.ui.DynamicItem[discord.ui.Button],
                 template=r"(?P<action>keep|discard|edit|upload|unupload):(?P<clip>[\w-]{1,80})"):
    """A button under a clip."""

    LOOKS = {"keep": ("Keep", "✅", Style.success), "discard": ("Discard", "✖️", Style.danger),
             "edit": ("Edit", "✏️", Style.secondary), "upload": ("Upload", "📤", Style.primary),
             "unupload": ("Take out of the queue", None, Style.secondary)}

    def __init__(self, action: str, clip_id: str, disabled: bool = False) -> None:
        label, emoji, style = self.LOOKS[action]
        super().__init__(discord.ui.Button(label=label, emoji=emoji, style=style, disabled=disabled,
                                           custom_id=f"{action}:{clip_id}"))
        self.action, self.clip_id = action, clip_id

    @classmethod
    async def from_custom_id(cls, interaction, item, match) -> "ClipButton":
        return cls(match["action"], match["clip"])

    async def callback(self, interaction: discord.Interaction) -> None:
        client = interaction.client
        if interaction.guild_id != client.config.guild_id:
            return
        if self.action == "edit":
            await open_editor(interaction, self.clip_id)
            return
        await interaction.response.defer()
        try:
            if self.action == "upload":
                await client.api.upload(self.clip_id)
            elif self.action == "unupload":
                clip = await client.api.cancel_upload(self.clip_id)
                if clip.get("discord_message_id") != str(interaction.message.id):
                    # Pressed under the answer to /upload
                    await interaction.edit_original_response(view=None, embed=cards.answer(
                        f"↩️ Took **{cards.esc(clip['title'])}** out of the upload queue"))
            else:
                await client.api.review(self.clip_id, "kept" if self.action == "keep" else "discarded", button=True)
        except ApiError as exc:
            await interaction.followup.send(embed=cards.answer(clip_problem(exc)))
            return
        await client.sync_soon()      # redraws the clip's message


def _view(*items) -> discord.ui.View:
    view = discord.ui.View(timeout=None)
    for item in items:
        if item is not None:
            view.add_item(item)
    return view


def clip_view(clip: dict) -> discord.ui.View:
    clip_id, review, upload = clip["clip_id"], clip.get("review"), clip.get("upload") or {}
    if upload.get("status") == "done" and upload.get("url"):
        return _view(discord.ui.Button(label="Watch on YouTube", url=upload["url"]))
    busy = upload.get("status") == "uploading"
    last = ClipButton("unupload", clip_id) if upload.get("status") == "queued" else \
        None if busy or review == "discarded" else ClipButton("upload", clip_id)
    return _view(ClipButton("keep", clip_id, disabled=review == "kept"),
                 ClipButton("discard", clip_id, disabled=busy or review == "discarded"),
                 ClipButton("edit", clip_id), last)


def job_view(job: dict) -> discord.ui.View | None:
    if job.get("status") in ACTIVE and not job.get("cancelling"):
        return _view(Press("job", "cancel", job["job_id"], "Cancel", "✖️"))
    if job.get("status") in ("failed", "cancelled") and job.get("source_url"):
        return _view(Press("job", "again", job["job_id"], "Try again", "🔁", Style.primary))
    return None


def clip_problem(exc: ApiError) -> str:
    return "❌ That clip is gone. Pick one from the list." if exc.status in (404, 405) else f"❌ {exc.message}"


# -- the pages -----------------------------------------------------------------------

def _options(entries) -> list[discord.SelectOption]:
    return [discord.SelectOption(label=shorten(str(label) or "Untitled", 100), value=str(value),
                                 description=shorten(note, 100) or None)
            for label, value, note in list(entries)[:MOST_OPTIONS]]


def _menu(page: str, action: str, hint: str, entries, arg: str = "", row: int = 0) -> Pick | None:
    options = _options(entries)
    return Pick(page, action, arg, hint, options, row) if options else None


def _nav(page: str) -> list[Press]:
    return [Press(key, "show", "", label, emoji, Style.primary if key == page else Style.secondary, row=4,
                  disabled=key == page) for key, label, emoji in PAGES]


def _refresh(page: str) -> Press:
    return Press(page, "refresh", "", "Refresh", "🔄", row=3)


def _new() -> Press:
    return Press("home", "new", "", "Clip a VOD", "🎬", Style.success, row=3)


async def _home(api, _pick):
    async def uploads():
        try:
            return await api.uploads()
        except ApiError:
            return None      # the rest of the page is still worth showing
    jobs, channel, waiting = await asyncio.gather(api.queue(), api.channel(), uploads())
    return cards.home_card(jobs, channel, waiting), [
        _new(), Press("downloads", "show", "", "Downloads", "🗄", row=3), _refresh("home")]


async def _jobs(api, _pick):
    jobs = await api.queue()
    return cards.jobs_card(jobs), [
        _menu("jobs", "cancel", "Cancel a VOD…", ((job_name(j), j["job_id"], j["status"]) for j in jobs)),
        _new(), _refresh("jobs")]


async def _channel(api, _pick):
    channel = await api.channel()
    embed = cards.channel_card(channel)
    if not channel.get("url"):
        return embed, [Press("channel", "set", "", "Set a channel", "📺", Style.success, row=3)]
    left = (await api.channel_queue())["left"] if channel.get("left") else []
    titles = [(v["title"], v["id"], "") for v in left]
    return embed, [
        _menu("channel", "first", "Move to the top…", titles[1:], row=0),
        _menu("channel", "skip", "Skip…", titles, row=1),
        Press("channel", "resume", "", "Resume", "▶️", Style.success, row=3) if channel.get("paused")
        else Press("channel", "pause", "", "Pause", "⏸️", row=3),
        Press("channel", "stop_now", "", "Stop the VOD now", "⏹️", Style.danger, row=3)
        if channel.get("paused") and channel.get("running") and not channel.get("stopping") else None,
        Press("channel", "set", "", "Change channel", row=3), _refresh("channel")]


async def _uploads(api, _pick):
    body = await api.uploads()
    waiting = [c for c in body["clips"] if c["upload"]["status"] == "queued"]
    return cards.uploads_card(body), [
        _menu("uploads", "remove", "Take a clip out…", ((c["title"], c["clip_id"], "") for c in waiting)),
        Press("uploads", "resume", "", "Resume uploads", "▶️", Style.success, row=3) if body.get("paused")
        else Press("uploads", "pause", "", "Pause uploads", "⏸️", row=3), _refresh("uploads")]


async def _settings(api, pick):
    body = await api.get_settings()
    about = body.get("descriptions") or {}
    items = [_menu("settings", "pick", "Change a setting…", ((k, k, about.get(k, "")) for k in body["settings"]))]
    if pick:
        now = str(body["settings"].get(pick))
        items.append(_menu("settings", "choose", f"{pick}: pick a value…",
                           ((c, c, "Now" if c == now.lower() else "") for c in body["choices"][pick]), arg=pick, row=1))
    return cards.settings_card(body), items


async def _downloads(api, _pick):
    cache = await api.cache()
    entries = reversed(cache.get("entries") or [])
    return cards.downloads_card(cache), [
        _menu("downloads", "clip", "Clip one again…",
              ((e.get("title") or e["key"], e["key"], fmt_size(int(e.get("size_bytes") or 0))) for e in entries)),
        _refresh("downloads")]


LOADERS = {"home": _home, "jobs": _jobs, "channel": _channel, "uploads": _uploads, "settings": _settings,
           "downloads": _downloads}


async def render(client, page: str, notice: str = "", pick: str = "") -> tuple[discord.Embed, discord.ui.View]:
    """A page as it is now; *notice* is what just happened."""
    try:
        embed, items = await LOADERS[page](client.api, pick)
    except ApiError as exc:
        embed, items = cards.answer(f"❌ {exc.message}"), [_refresh(page)]
    if notice:
        embed.description = shorten(f"{notice}\n\n{embed.description or ''}", cards.DESCRIPTION_LIMIT)
    return embed, _view(*items, *_nav(page))


async def show(interaction: discord.Interaction, page: str, work=None) -> None:
    """Answer a command with a page, after *work* if there's any."""
    await interaction.response.defer(thinking=True)
    notice = ""
    if work is not None:
        try:
            notice = await work() or ""
        except ApiError as exc:
            notice = f"❌ {exc.message}"
    embed, view = await render(interaction.client, page, notice)
    await interaction.followup.send(embed=embed, view=view)


# -- what the buttons do ----------------------------------------------------------------

async def _cancel_job(client, interaction, arg):
    await client.api.cancel(arg)
    return "⏹ Cancelling it"


async def _job_again(client, interaction, arg):
    job = await client.api.get_job(arg)
    where, problem = await client.start_job(interaction.channel, job["source_url"], "", {})
    if not where:
        return f"❌ {problem}"
    return f"🔁 Started again in {where.mention}"


async def _clip_download(client, interaction, arg):
    where, problem = await client.start_job(interaction.channel, "", arg, {})
    return f"🎬 Started. Follow along in {where.mention}" if where else f"❌ {problem}"


async def _channel_first(client, interaction, arg):
    await client.api.move_in_channel(arg, "first")


async def _channel_skip(client, interaction, arg):
    await client.api.move_in_channel(arg, "skip")
    return "Skipped. You can put it back on the web page."


async def _channel_pause(client, interaction, arg):
    await client.api.pause_channel(False)


async def _channel_stop_now(client, interaction, arg):
    await client.api.pause_channel(True)


async def _channel_resume(client, interaction, arg):
    await client.api.resume_channel()


async def _upload_remove(client, interaction, arg):
    clip = await client.api.cancel_upload(arg)
    await client.sync_soon()
    return f"↩️ Took **{cards.esc(clip['title'])}** out"


async def _uploads_pause(client, interaction, arg):
    await client.api.update_settings({"uploads_paused": True})


async def _uploads_resume(client, interaction, arg):
    await client.api.update_settings({"uploads_paused": False})


async def _setting_choose(client, interaction, arg):
    key, _, value = arg.partition("=")
    return await change_setting(client, key, value)


ACTIONS = {
    ("job", "cancel"): _cancel_job, ("jobs", "cancel"): _cancel_job, ("job", "again"): _job_again,
    ("downloads", "clip"): _clip_download, ("channel", "first"): _channel_first, ("channel", "skip"): _channel_skip,
    ("channel", "pause"): _channel_pause, ("channel", "stop_now"): _channel_stop_now,
    ("channel", "resume"): _channel_resume, ("uploads", "remove"): _upload_remove,
    ("uploads", "pause"): _uploads_pause, ("uploads", "resume"): _uploads_resume,
    ("settings", "choose"): _setting_choose,
}


async def change_setting(client, key: str, value) -> str:
    new = (await client.api.update_settings({key: value}))["settings"].get(key)
    return f"✅ `{key}` is now **{cards.esc(cards.setting_value(new))}**"


async def act(interaction: discord.Interaction, page: str, action: str, arg: str) -> None:
    """Do what a button or menu says and redraw its message."""
    client = interaction.client
    if interaction.guild_id != client.config.guild_id:
        return
    pick = ""
    # A form has to be the first answer
    try:
        if action == "new":
            await interaction.response.send_modal(ClipForm())
            return
        if (page, action) == ("channel", "set"):
            await interaction.response.send_modal(ChannelForm(await client.api.channel()))
            return
        if (page, action) == ("settings", "pick"):
            body = await client.api.get_settings()
            if not (body.get("choices") or {}).get(arg):
                await interaction.response.send_modal(SettingForm(arg, body))
                return
            pick = arg
    except ApiError as exc:
        await interaction.response.send_message(embed=cards.answer(f"❌ {exc.message}"))
        return
    await interaction.response.defer()
    notice, work = "", ACTIONS.get((page, action))
    if work:
        try:
            notice = await work(client, interaction, arg) or ""
        except ApiError as exc:
            notice = f"❌ {exc.message}"
    if page == "job":      # the status message of a VOD
        if notice.startswith(("❌", "🔁")):
            await interaction.followup.send(embed=cards.answer(notice))
        try:
            job = await client.api.get_job(arg)
        except ApiError:
            return
        await interaction.edit_original_response(content=None, embed=cards.job_card(job),
                                                 view=None if notice.startswith("🔁") else job_view(job))
        return
    if page in LOADERS:
        embed, view = await render(client, page, notice, pick)
        await interaction.edit_original_response(embed=embed, view=view)


# -- forms ----------------------------------------------------------------------------

class ClipForm(discord.ui.Modal, title="Clip a VOD"):
    links = discord.ui.TextInput(label="YouTube or Twitch links", style=discord.TextStyle.paragraph, max_length=2000,
                                 placeholder="One or more, each on its own line")

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await interaction.client.start_vods(interaction, self.links.value, "", {})


class ChannelForm(discord.ui.Modal, title="Clip a channel"):
    link = discord.ui.TextInput(label="The channel's YouTube link or @name", max_length=200)
    months = discord.ui.TextInput(label="Months of past videos (0 = only new ones)", max_length=4, default="10")

    def __init__(self, channel: dict) -> None:
        super().__init__()
        self.link.default = channel.get("url") or None
        self.months.default = str(channel.get("months", 10))[:4]

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        try:
            await interaction.client.api.set_channel(self.link.value, self.months.value, home_of(interaction))
            notice = ""
        except ApiError as exc:
            notice = f"❌ {exc.message}"
        embed, view = await render(interaction.client, "channel", notice)
        await interaction.edit_original_response(embed=embed, view=view)


class SettingForm(discord.ui.Modal):
    def __init__(self, key: str, body: dict) -> None:
        super().__init__(title=shorten(f"Change {key}", 45))
        self.key = key
        about = (body.get("descriptions") or {}).get(key, "")
        self.value = discord.ui.TextInput(label=key, required=False, max_length=200, placeholder=shorten(about, 100) or None,
                                          default=str(body["settings"].get(key, "")) or None)
        self.add_item(self.value)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer()
        try:
            notice = await change_setting(interaction.client, self.key, self.value.value)
        except ApiError as exc:
            notice = f"❌ {exc.message}"
        embed, view = await render(interaction.client, "settings", notice)
        await interaction.edit_original_response(embed=embed, view=view)


class EditClipModal(discord.ui.Modal):
    """A clip's text, filled in as it is now."""

    def __init__(self, clip: dict) -> None:
        super().__init__(title="Edit clip", timeout=1800)
        self.clip_id = clip["clip_id"]
        self.title_input = discord.ui.TextInput(
            label="Title", default=clip["title"][:MAX_TITLE], max_length=MAX_TITLE)
        self.description_input = discord.ui.TextInput(
            label="Description", style=discord.TextStyle.paragraph, required=False,
            default=clip["description"][:MAX_DESCRIPTION] or None, max_length=MAX_DESCRIPTION)
        self.hashtags_input = discord.ui.TextInput(
            label=f"Hashtags (up to {MAX_HASHTAGS})", required=False, max_length=1000,
            style=discord.TextStyle.paragraph,
            default=" ".join(clip["hashtags"])[:1000] or None)
        for item in (self.title_input, self.description_input, self.hashtags_input):
            self.add_item(item)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await interaction.response.defer(thinking=True)
        try:
            clip = await interaction.client.save_clip(self.clip_id, {
                "title": self.title_input.value,
                "description": self.description_input.value,
                "hashtags": self.hashtags_input.value,
            })
            text = f"✏️ Saved **{cards.esc(clip['title'])}**"
        except ApiError as exc:
            text = clip_problem(exc)
        await interaction.followup.send(embed=cards.answer(text))


async def open_editor(interaction: discord.Interaction, clip_id: str) -> None:
    # A form has to be the first answer, so this can't be deferred
    try:
        current = await interaction.client.api.get_clip(clip_id)
    except ApiError as exc:
        await interaction.response.send_message(embed=cards.answer(clip_problem(exc)))
        return
    await interaction.response.send_modal(EditClipModal(current))


def home_of(interaction: discord.Interaction) -> str:
    """The channel to post in: the one a thread belongs to."""
    here = interaction.channel
    return str(here.parent_id if isinstance(here, discord.Thread) else interaction.channel_id)
