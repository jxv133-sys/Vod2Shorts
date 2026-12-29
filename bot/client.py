"""The Discord side: slash commands, live job status, clip posts and reviews.

Everything about jobs lives on the web server; the bot keeps no state of its
own beyond the tasks that are following jobs right now, so it can be
restarted at any time and picks up where it left off.
"""

import asyncio
import io
import logging
import time
from dataclasses import dataclass
from typing import Literal, Optional

import aiohttp
import discord
from discord import app_commands

from bot import cards
from bot.api import ApiClient, ApiError
from bot.config import BotConfig
from bot.format import (ACTIVE, NO_PREVIEW, EditThrottle, clip_label, fmt_size, job_name, preview_note,
                        upload_result, upload_when)
from bot.panels import (ClipButton, Pick, Press, change_setting, clip_problem, clip_view, home_of, job_view, open_editor,
                        show)
from bot.reactions import DISCARD, KEEP, review_from_counts
from clip_text import MAX_HASHTAGS, clean_hashtags
from settings_schema import DEFAULT_SETTINGS

logger = logging.getLogger("vod2shorts.bot")

POLL_SECONDS = 4.0
STATUS_EDIT_INTERVAL = 5.0
# Re-read reactions on posted clips this often, to catch any made while the
# bot or the server was down
RECONCILE_INTERVAL = 30 * 60
# Bring messages up to date with edits made in the web GUI this often
SYNC_INTERVAL = 15.0
MAX_LINKS = 10
DEFAULT_UPLOAD_LIMIT = 10 * 1024 * 1024
UPLOAD_HEADROOM = 512 * 1024
THREAD_NAME_LIMIT = 100


async def _send(channel, embed: discord.Embed, **more) -> discord.Message:
    """Send a card, or its text where the bot lacks the Embed Links permission."""
    try:
        return await channel.send(embed=embed, **more)
    except discord.Forbidden:
        logger.warning("Couldn't send a card; the bot needs the Embed Links permission")
        if more.get("file"):
            more["file"].reset()
        return await channel.send(cards.plain(embed), **more)


async def _redraw(message, embed: discord.Embed, view: Optional[discord.ui.View]) -> None:
    try:
        await message.edit(content=None, embed=embed, view=view)
    except discord.NotFound:
        raise
    except discord.Forbidden:
        await message.edit(content=cards.plain(embed), embed=None, view=view)


def _said(message) -> str:
    """Everything a message says, in its text and its cards."""
    return "\n".join([message.content or "", *(cards.plain(e, 6000) for e in message.embeds)])


@dataclass
class Targets:
    """Where a job's messages go."""
    status: Optional[discord.PartialMessage]
    clips: Optional[discord.abc.Messageable]
    thread: Optional[discord.Thread]


class GuildOnlyTree(app_commands.CommandTree):
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.guild_id != self.client.config.guild_id:
            await interaction.response.send_message(
                "This bot only works in its home server.", ephemeral=True)
            return False
        return True

    async def on_error(self, interaction: discord.Interaction,
                       error: app_commands.AppCommandError) -> None:
        logger.exception("Command failed", exc_info=error)
        text = "Something went wrong running that command — check the bot's logs."
        try:
            if interaction.response.is_done():
                await interaction.followup.send(text)
            else:
                await interaction.response.send_message(text)
        except discord.HTTPException:
            pass


class VodBot(discord.Client):
    def __init__(self, config: BotConfig) -> None:
        intents = discord.Intents.none()
        intents.guilds = True
        intents.guild_reactions = True
        # Titles come from video metadata: never let one ping @everyone
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.config = config
        self.guild_obj = discord.Object(config.guild_id)
        self.tree = GuildOnlyTree(self)
        self.api: Optional[ApiClient] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._followers: dict = {}
        self._message_locks: dict = {}
        self._sync_lock = asyncio.Lock()
        self._resumed = False

    # -- lifecycle ---------------------------------------------------------------

    async def setup_hook(self) -> None:
        self._session = aiohttp.ClientSession()
        self.api = ApiClient(self.config.api_url, self.config.api_token, self._session)
        self.add_dynamic_items(ClipButton, Press, Pick)
        await self.tree.sync(guild=self.guild_obj)
        logger.info("Slash commands synced to guild %s", self.config.guild_id)

    async def close(self) -> None:
        for task in list(self._followers.values()):
            task.cancel()
        await super().close()
        if self._session is not None:
            await self._session.close()

    async def on_ready(self) -> None:
        logger.info("Logged in as %s", self.user)
        for guild in list(self.guilds):
            await self._leave_if_foreign(guild)
        if not self._resumed:
            self._resumed = True
            asyncio.create_task(self._resume_following())
            asyncio.create_task(self._reconcile_loop())
            asyncio.create_task(self._sync_loop())

    async def on_guild_join(self, guild: discord.Guild) -> None:
        await self._leave_if_foreign(guild)

    async def _leave_if_foreign(self, guild: discord.Guild) -> None:
        if guild.id != self.config.guild_id:
            logger.warning("Leaving guild %s (%s): not the configured server", guild.name, guild.id)
            try:
                await guild.leave()
            except discord.HTTPException:
                logger.exception("Couldn't leave guild %s", guild.id)

    async def _resume_following(self) -> None:
        """Pick up jobs that were being followed before a restart."""
        delay = 5.0
        while True:
            try:
                jobs = await self.api.following()
                break
            except ApiError as exc:
                logger.warning("Can't list jobs to resume yet (%s); retrying", exc.message)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 120.0)
        for job in jobs:
            if job.get("discord_channel_id"):
                self.start_following(job["job_id"])
        if jobs:
            logger.info("Resumed following %d job(s)", len(jobs))

    async def follow_channel(self) -> None:
        """Follow jobs that the server started from the channel it clips by itself."""
        for job in await self.api.following():
            if job.get("source") == "channel" and job.get("discord_channel_id"):
                self.start_following(job["job_id"])

    async def _reconcile_loop(self) -> None:
        while True:
            try:
                await self.reconcile_reviews()
            except ApiError as exc:
                logger.warning("Couldn't re-check reviews: %s", exc.message)
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("Re-checking reviews failed")
            await asyncio.sleep(RECONCILE_INTERVAL)

    async def reconcile_reviews(self) -> None:
        """Make every posted clip's review match the reactions on its message."""
        for item in await self.api.posted_clips():
            if not item.get("channel_id") or not item.get("message_id"):
                continue
            lock = self._message_locks.setdefault(int(item["message_id"]), asyncio.Lock())
            async with lock:
                try:
                    channel = self.get_partial_messageable(int(item["channel_id"]))
                    message = await channel.fetch_message(int(item["message_id"]))
                except discord.HTTPException:
                    continue  # message or channel deleted
                counts, _ = _reaction_counts(message)
                review = review_from_counts(counts[KEEP], counts[DISCARD])
                if review != item.get("review"):
                    await self._set_review(item["clip_id"], review, message)

    async def _sync_loop(self) -> None:
        while True:
            await asyncio.sleep(SYNC_INTERVAL)
            try:
                await self.sync_messages()
            except ApiError as exc:
                logger.warning("Couldn't check for clip edits: %s", exc.message)
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("Updating clip messages failed")
            try:
                await self.follow_channel()
            except ApiError as exc:
                logger.warning("Couldn't check for new VODs of the channel: %s", exc.message)
            except Exception:  # noqa: BLE001 — keep the loop alive
                logger.exception("Following the channel's VODs failed")

    async def sync_messages(self) -> None:
        """Rewrite the message of every clip that was edited or reviewed elsewhere."""
        async with self._sync_lock:
            for clip in await self.api.changed_clips():
                message_id = int(clip["discord_message_id"])
                lock = self._message_locks.setdefault(message_id, asyncio.Lock())
                async with lock:
                    try:
                        channel = self.get_partial_messageable(int(clip["channel_id"] or 0))
                        message = await channel.fetch_message(message_id)
                        before = _said(message)
                        news = upload_result(clip)
                        await _redraw(message, cards.clip_card(clip, clip["total"], preview_note(before)),
                                      clip_view(clip))
                        if news and news not in before:  # an edit alone notifies nobody
                            await _send(channel, cards.answer(f"**{cards.esc(clip['title'])}**\n{news}"))
                    except discord.NotFound:
                        pass  # the message was deleted; nothing to update
                    except discord.HTTPException as exc:
                        logger.warning("Couldn't update clip message %s: %s", message_id, exc)
                        continue  # stays pending
                await self.api.mark_synced(clip["clip_id"], clip["sync"])

    async def sync_soon(self) -> None:
        """Update messages now if possible; the loop catches up otherwise."""
        try:
            await self.sync_messages()
        except (ApiError, discord.HTTPException) as exc:
            logger.warning("Clip messages will update later: %s", exc)

    async def _set_review(self, clip_id: str, review: str, message: discord.Message) -> None:
        await self.api.review(clip_id, review)
        try:
            clip = await self.api.get_clip(clip_id)
            await _redraw(message, cards.clip_card(clip, clip["total"], preview_note(_said(message))), clip_view(clip))
        except (ApiError, discord.HTTPException) as exc:
            logger.warning("Couldn't update the message of clip %s: %s", clip_id, exc)

    # -- following a job -----------------------------------------------------------

    def start_following(self, job_id: str, targets: Optional[Targets] = None) -> None:
        task = self._followers.get(job_id)
        if task is not None and not task.done():
            return
        task = asyncio.create_task(self._follow(job_id, targets))
        self._followers[job_id] = task
        task.add_done_callback(lambda _t: self._followers.pop(job_id, None))

    async def _targets(self, job: dict) -> Targets:
        chan_id = int(job.get("discord_channel_id") or 0)
        msg_id = int(job.get("discord_status_message_id") or 0)
        if not chan_id:
            return Targets(None, None, None)
        clips_channel = self.get_partial_messageable(chan_id)
        status_chan_id = chan_id
        thread = None
        # A thread started from the status message has the message's id
        if msg_id and msg_id == chan_id:
            try:
                channel = self.get_channel(chan_id) or await self.fetch_channel(chan_id)
                if isinstance(channel, discord.Thread):
                    thread = channel
                    status_chan_id = channel.parent_id
            except discord.HTTPException:
                logger.warning("Couldn't look up thread %s", chan_id)
        if msg_id:
            status = self.get_partial_messageable(status_chan_id).get_partial_message(msg_id)
        else:
            # Created but never got a status message (bot stopped in between)
            sent = await _send(clips_channel, cards.job_card(job), view=job_view(job))
            if job.get("source") == "channel":
                try:
                    thread = await sent.create_thread(name="VOD", auto_archive_duration=1440)
                except (discord.HTTPException, ValueError, AttributeError):
                    logger.info("Couldn't create a thread in %s; posting clips in the channel", chan_id)
            await self.api.set_job_discord(job["job_id"], str(thread.id if thread else chan_id), str(sent.id))
            status = clips_channel.get_partial_message(sent.id)
            clips_channel = thread or clips_channel
        return Targets(status, clips_channel, thread)

    async def _follow(self, job_id: str, targets: Optional[Targets]) -> None:
        throttle = EditThrottle(STATUS_EDIT_INTERVAL)
        renamed = False
        failures = 0
        try:
            while True:
                try:
                    job = await self.api.get_job(job_id)
                    failures = 0
                    if targets is None:
                        targets = await self._targets(job)
                    now = time.time()
                    embed = cards.job_card(job)
                    text = str(embed.to_dict())
                    terminal = job["status"] not in ACTIVE
                    changed = throttle.force(text, now) if terminal else throttle.ready(text, now)
                    if changed and targets.status is not None:
                        try:
                            await _redraw(targets.status, embed, job_view(job))
                        except discord.HTTPException as exc:
                            logger.warning("Couldn't edit status for %s: %s", job_id, exc)
                    if not renamed and targets.thread is not None and job.get("video_title"):
                        renamed = await self._rename_thread(targets.thread, job["video_title"])
                    if terminal:
                        if not job.get("clips_posted"):
                            if job["status"] == "done" and targets.clips is not None:
                                await self._post_clips(job, targets.clips)
                            await self.api.mark_posted(job_id)
                        return
                except ApiError as exc:
                    if exc.status == 404:
                        logger.warning("Job %s is gone from the server; stop following", job_id)
                        return
                    failures += 1
                    if failures in (1, 10) or failures % 50 == 0:
                        logger.warning("Following %s: %s", job_id, exc.message)
                    await asyncio.sleep(min(60.0, POLL_SECONDS * failures))
                    continue
                await asyncio.sleep(POLL_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — keep the bot alive
            logger.exception("Stopped following job %s", job_id)

    async def _rename_thread(self, thread: discord.Thread, title: str) -> bool:
        name = title[:THREAD_NAME_LIMIT]
        if thread.name == name:
            return True
        try:
            await thread.edit(name=name)
        except discord.HTTPException as exc:
            logger.info("Couldn't rename thread %s: %s", thread.id, exc)
        return True

    def _upload_limit(self) -> int:
        guild = self.get_guild(self.config.guild_id)
        limit = guild.filesize_limit if guild is not None else DEFAULT_UPLOAD_LIMIT
        return max(1_000_000, limit - UPLOAD_HEADROOM)

    async def _post_clips(self, job: dict, channel: discord.abc.Messageable) -> None:
        clips = sorted(job.get("clips") or [], key=lambda c: c.get("rank") or 0)
        total = len(clips)
        max_bytes = self._upload_limit()
        for clip in clips:
            if clip.get("discord_message_id"):
                continue  # posted before a restart
            note = ""
            data = None
            try:
                data = await self.api.preview(clip["clip_id"], max_bytes)
                if data is None:
                    note = NO_PREVIEW
            except ApiError as exc:
                note = f"_(No preview: {exc.message})_"
            embed = cards.clip_card(clip, total, note)
            message = None
            if data is not None:
                try:
                    message = await _send(
                        channel, embed, view=clip_view(clip),
                        file=discord.File(io.BytesIO(data), filename=f"clip_{clip.get('rank', 0)}.mp4"))
                except discord.HTTPException as exc:
                    logger.warning("Upload of clip %s failed (%s); posting text only",
                                   clip["clip_id"], exc)
                    embed = cards.clip_card(clip, total, NO_PREVIEW)
            if message is None:
                try:
                    message = await _send(channel, embed, view=clip_view(clip))
                except discord.HTTPException:
                    logger.exception("Couldn't post clip %s", clip["clip_id"])
                    continue
            await self.api.set_clip_message(clip["clip_id"], str(message.id))

    # -- reactions -----------------------------------------------------------------

    async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent) -> None:
        await self._on_reaction(payload, added=True)

    async def on_raw_reaction_remove(self, payload: discord.RawReactionActionEvent) -> None:
        await self._on_reaction(payload, added=False)

    async def save_clip(self, clip_id: str, changes: dict) -> dict:
        """Save an edit and update the clip's message right away."""
        clip = await self.api.edit_clip(clip_id, changes)
        await self.sync_soon()
        return clip

    async def _on_reaction(self, payload: discord.RawReactionActionEvent, added: bool) -> None:
        if payload.guild_id != self.config.guild_id:
            return
        if self.user is not None and payload.user_id == self.user.id:
            return
        emoji = str(payload.emoji)
        if emoji not in (KEEP, DISCARD):
            return
        lock = self._message_locks.setdefault(payload.message_id, asyncio.Lock())
        try:
            async with lock:
                await self._apply_reaction(payload, emoji, added)
        except ApiError as exc:
            logger.warning("Review for message %s failed: %s", payload.message_id, exc.message)
        except discord.HTTPException as exc:
            logger.warning("Review for message %s: Discord error %s", payload.message_id, exc)

    async def _apply_reaction(self, payload: discord.RawReactionActionEvent, emoji: str,
                              added: bool) -> None:
        found = await self.api.clip_for_message(str(payload.message_id))
        if found is None:
            return
        channel = self.get_partial_messageable(payload.channel_id)
        message = await channel.fetch_message(payload.message_id)

        counts, reactions = _reaction_counts(message)
        if added:
            # The person's latest choice wins over their earlier one
            opposite = DISCARD if emoji == KEEP else KEEP
            other = reactions.get(opposite)
            if other is not None and counts[opposite] > 0 and \
                    await _reacted(other, payload.user_id):
                counts[opposite] -= 1
                try:
                    await message.remove_reaction(opposite, discord.Object(payload.user_id))
                except discord.HTTPException:
                    pass  # needs Manage Messages; the review is right either way

        review = review_from_counts(counts[KEEP], counts[DISCARD])
        if review == found.get("review"):
            return
        await self._set_review(found["clip_id"], review, message)

    # -- starting VODs -----------------------------------------------------------------

    async def start_vods(self, interaction: discord.Interaction, link: str, cached: str, overrides: dict) -> None:
        """Start a job per link, or one from a downloaded VOD, and say where to follow them."""
        channel = interaction.channel
        only = self.config.channel_id
        if only and (channel is None or channel.id != only):
            await interaction.response.send_message(embed=cards.answer(f"❌ Use /clip in <#{only}>."))
            return
        link = link.strip()
        cached = cached.strip()
        if bool(link) == bool(cached):
            await interaction.response.send_message(embed=cards.answer(
                "❌ Give either `link` (a YouTube or Twitch VOD) or `cached` "
                "(a VOD that's already downloaded), not both."))
            return
        links = list(dict.fromkeys(link.replace(",", " ").split()))
        if len(links) > MAX_LINKS:
            await interaction.response.send_message(embed=cards.answer(
                f"❌ That's {len(links)} links; the most in one go is {MAX_LINKS}."))
            return
        await interaction.response.defer(thinking=True)
        if len(links) > 1:
            lines = [f"🎬 {interaction.user.mention} started {len(links)} VODs:"]
            for one in links:
                where, problem = await self.start_job(channel, one, "", overrides)
                # <link> stops Discord from embedding the video a second time
                lines.append(f"• <{one}> — {where.mention}" if where else f"❌ <{one}> — {problem}")
            await interaction.followup.send(embed=cards.answer("\n".join(
                line if len(line) <= 300 else line[:299] + "…" for line in lines)))
            return
        where, problem = await self.start_job(channel, link, cached, overrides)
        what = f"<{link}>" if link else f"the downloaded VOD `{cached}`"
        await interaction.followup.send(embed=cards.answer(
            f"🎬 {interaction.user.mention} started a job for {what} — "
            f"follow along in {where.mention}" if where else f"❌ {problem}"))

    async def start_job(self, channel, link: str, cached: str, overrides: dict) -> tuple:
        """Start one VOD with its own status message and thread.

        Returns (where its clips go, "") or (None, what went wrong)."""
        only = self.config.channel_id
        if only and channel.id != only:
            return None, f"VODs are started in <#{only}>."
        try:
            job_id = await self.api.create_job(link, str(channel.id), overrides,
                                                 cached=cached or None)
        except ApiError as exc:
            return None, exc.message
        placeholder = {"job_id": job_id, "status": "queued", "source_url": link or cached,
                       "created_at": time.time()}
        try:
            status = await _send(channel, cards.job_card(placeholder), view=job_view(placeholder))
        except discord.HTTPException:
            try:
                await self.api.cancel(job_id)
            except ApiError:
                pass
            return None, ("I can't post in this channel, so I cancelled the job. "
                          "Check my Send Messages and Embed Links permissions here.")
        thread = None
        try:
            thread = await status.create_thread(name="VOD", auto_archive_duration=1440)
        except (discord.HTTPException, ValueError, AttributeError):
            logger.info("Couldn't create a thread in %s; posting clips in the channel", channel.id)
        clip_channel = thread or channel
        try:
            await self.api.set_job_discord(job_id, str(clip_channel.id), str(status.id))
        except ApiError as exc:
            logger.warning("Couldn't save Discord ids for %s: %s", job_id, exc.message)
        self.start_following(job_id, Targets(
            channel.get_partial_message(status.id), clip_channel, thread))
        return clip_channel, ""


def _reaction_counts(message: discord.Message) -> tuple:
    """People's ✅/❌ counts on *message* (the bot's own excluded), and the
    reaction objects by emoji."""
    counts = {KEEP: 0, DISCARD: 0}
    reactions = {}
    for reaction in message.reactions:
        key = str(reaction.emoji)
        if key in counts:
            counts[key] = max(0, reaction.count - (1 if reaction.me else 0))
            reactions[key] = reaction
    return counts, reactions


async def _reacted(reaction: discord.Reaction, user_id: int) -> bool:
    async for user in reaction.users():
        if user.id == user_id:
            return True
    return False


# -- slash commands -----------------------------------------------------------------

async def _deferred(interaction: discord.Interaction, make_text) -> None:
    """Defer, run *make_text*, and send its text (or the API's error).

    Replies are public so everyone in the channel sees them.
    """
    await interaction.response.defer(thinking=True)
    try:
        text = await make_text()
    except ApiError as exc:
        text = f"❌ {exc.message}"
    await interaction.followup.send(embed=cards.answer(text))


async def queue_upload(interaction: discord.Interaction, clip_id: str) -> None:
    """Queue a clip for YouTube and say when it goes up, with a way to undo it."""
    await interaction.response.defer(thinking=True)
    try:
        clip = await interaction.client.api.upload(clip_id)
    except ApiError as exc:
        await interaction.followup.send(embed=cards.answer(clip_problem(exc)))
        return
    view = discord.ui.View(timeout=None)
    view.add_item(ClipButton("unupload", clip["clip_id"]))
    await interaction.followup.send(
        embed=cards.answer(f"📤 **{cards.esc(clip['title'])}** {upload_when(clip['upload'])}"), view=view)
    await interaction.client.sync_soon()


async def _quietly(change) -> None:
    """Make a change whose answer the page shows anyway."""
    await change


def build_client(config: BotConfig) -> VodBot:
    client = VodBot(config)
    api = lambda: client.api  # noqa: E731 — set in setup_hook
    guild = client.guild_obj

    @app_commands.command(name="clip", description="Find highlight clips in a YouTube or Twitch VOD")
    @app_commands.describe(link=f"YouTube or Twitch VOD link; up to {MAX_LINKS}, separated by spaces",
                           cached="Or pick a VOD that's already downloaded (no download)",
                           clips="How many clips (default from /settings)",
                           quality="Max download resolution",
                           llm="Score with the LLM this time")
    async def clip(interaction: discord.Interaction, link: Optional[str] = None,
                   cached: Optional[str] = None,
                   clips: Optional[app_commands.Range[int, 1, 20]] = None,
                   quality: Optional[Literal[360, 480, 720, 1080]] = None,
                   llm: Optional[bool] = None) -> None:
        overrides = {k: v for k, v in (("clips", clips), ("quality", quality), ("llm", llm))
                     if v is not None}
        await client.start_vods(interaction, link or "", cached or "", overrides)

    @clip.autocomplete("cached")
    async def cached_autocomplete(interaction: discord.Interaction, current: str) -> list:
        try:
            entries = (await api().cache()).get("entries") or []
        except ApiError:
            return []
        choices = []
        for e in reversed(entries):  # newest first
            label = f"{e.get('title') or e['key']} ({fmt_size(int(e.get('size_bytes') or 0))})"
            if current.lower() in (label + e["key"]).lower():
                choices.append(app_commands.Choice(name=label[:100], value=e["key"]))
        return choices[:25]

    @app_commands.command(name="menu", description="Everything in one place: VODs, channel, uploads, settings")
    async def menu(interaction: discord.Interaction) -> None:
        await show(interaction, "home")

    @app_commands.command(name="jobs", description="Show running and queued jobs")
    async def jobs(interaction: discord.Interaction) -> None:
        await show(interaction, "jobs")

    @app_commands.command(name="cancel", description="Cancel a running or queued job")
    @app_commands.describe(job="The job to cancel")
    async def cancel(interaction: discord.Interaction, job: str) -> None:
        async def text():
            wanted = job.strip()
            queue = await api().queue()
            matches = []
            if wanted:
                matches = [j for j in queue if j["job_id"] == wanted]
                if not matches:
                    matches = [j for j in queue if j["job_id"].startswith(wanted)]
            if len(matches) != 1:
                return "❌ No running or queued job matches that." if not matches else \
                    "❌ That matches more than one job — pick one from the list."
            await api().cancel(matches[0]["job_id"])
            return f"⏹ Cancelling **{cards.esc(job_name(matches[0]))}**"
        await _deferred(interaction, text)

    @cancel.autocomplete("job")
    async def cancel_autocomplete(interaction: discord.Interaction,
                                  current: str) -> list:
        try:
            queue = await api().queue()
        except ApiError:
            return []
        choices = []
        for j in queue:
            label = f"{j.get('video_title') or j.get('source_url') or 'Job'} ({j['status']})"
            if current.lower() in (label + j["job_id"]).lower():
                choices.append(app_commands.Choice(name=label[:100], value=j["job_id"]))
        return choices[:25]

    settings_group = app_commands.Group(name="settings", description="View or change settings")

    @settings_group.command(name="show", description="Show every setting")
    async def settings_show(interaction: discord.Interaction) -> None:
        await show(interaction, "settings")

    @settings_group.command(name="set", description="Change a setting")
    @app_commands.describe(key="Setting to change", value="New value")
    @app_commands.choices(key=[app_commands.Choice(name=k, value=k) for k in DEFAULT_SETTINGS])
    async def settings_set(interaction: discord.Interaction, key: str, value: str) -> None:
        async def text():
            return await change_setting(client, key, value)
        await _deferred(interaction, text)

    channel_group = app_commands.Group(name="channel", description="Clip every video of a YouTube channel")

    @channel_group.command(name="set", description="Clip a channel's new uploads and past videos, posted here")
    @app_commands.describe(link="The channel's YouTube link or @name",
                           months="How many months of past videos to clip too (default 10, 0 = none)")
    async def channel_set(interaction: discord.Interaction, link: str,
                          months: app_commands.Range[int, 0, 60] = 10) -> None:
        async def work():
            await api().set_channel(link, months, home_of(interaction))
        await show(interaction, "channel", work)

    @channel_group.command(name="show", description="How far the channel has got")
    async def channel_show(interaction: discord.Interaction) -> None:
        await show(interaction, "channel")

    @channel_group.command(name="again", description="Clip all of the channel's videos again (downloads are kept)")
    @app_commands.describe(delete_old="Delete their old clips first, except ones you kept or uploaded")
    async def channel_again(interaction: discord.Interaction, delete_old: bool) -> None:
        async def work():
            result = await api().channel_again(delete_old)
            gone = f" Deleted {result['deleted']} old clip(s)." if delete_old else ""
            return f"🔁 Clipping everything again.{gone}"
        await show(interaction, "channel", work)

    @channel_group.command(name="pause", description="Take a break from the channel; links you send still run")
    @app_commands.describe(now="Also stop the VOD being clipped now; it goes back to the top of the list")
    async def channel_pause(interaction: discord.Interaction, now: bool = False) -> None:
        await show(interaction, "channel", lambda: _quietly(api().pause_channel(now)))

    @channel_group.command(name="resume", description="Go on with the channel after a pause")
    async def channel_resume(interaction: discord.Interaction) -> None:
        await show(interaction, "channel", lambda: _quietly(api().resume_channel()))

    @channel_group.command(name="stop", description="Stop clipping the channel")
    async def channel_stop(interaction: discord.Interaction) -> None:
        async def text():
            await api().stop_channel()
            return "⏹ Stopped. A VOD that's being clipped now still finishes."
        await _deferred(interaction, text)

    @app_commands.command(name="cache", description="List cached VODs and when they expire")
    async def cache(interaction: discord.Interaction) -> None:
        await show(interaction, "downloads")

    async def clip_choices(interaction: discord.Interaction, current: str) -> list:
        """Clips by title; inside a VOD's thread, only that VOD's."""
        try:
            clips = await api().all_clips()
        except ApiError:
            return []
        here = [c for c in clips if c.get("thread_id") == str(interaction.channel_id)]
        labels = [(clip_label(c, with_vod=not here), c["clip_id"]) for c in here or clips]
        return [app_commands.Choice(name=label, value=clip_id) for label, clip_id in labels
                if current.lower() in label.lower()][:25]

    @app_commands.command(name="edit", description="Change a clip's title, description and hashtags")
    @app_commands.describe(clip="The clip to edit")
    @app_commands.autocomplete(clip=clip_choices)
    async def edit(interaction: discord.Interaction, clip: str) -> None:
        await open_editor(interaction, clip.strip() or "-")

    async def vod_choices(interaction: discord.Interaction, current: str) -> list:
        """VODs with clips, each standing for one of its clips; in a thread, its own."""
        try:
            clips = await api().all_clips()
        except ApiError:
            return []
        clips = [c for c in clips if c.get("thread_id") == str(interaction.channel_id)] or clips
        vods = {}
        for c in clips:
            vods.setdefault(c["job_id"], (c.get("video_title") or "Untitled VOD", c["clip_id"]))
        return [app_commands.Choice(name=title[:100], value=clip_id) for title, clip_id in vods.values()
                if current.lower() in title.lower()][:25]

    @app_commands.command(name="game", description="Correct a VOD's game; its hashtag goes on every clip")
    @app_commands.describe(vod="The VOD", name="The game's name, or “none” to take the hashtag off")
    @app_commands.autocomplete(vod=vod_choices)
    async def game(interaction: discord.Interaction, vod: str, name: str) -> None:
        async def text():
            wanted = "" if name.strip().lower() == "none" else name
            try:
                saved = await api().set_game(vod.strip() or "-", wanted)
            except ApiError as exc:
                return "❌ No such VOD — pick one from the list." if exc.status in (404, 405) \
                    else f"❌ {exc.message}"
            await client.sync_soon()
            done = f"is **{saved['game']}** ({saved['tag']})" if saved["game"] else "has no game now"
            return f"🎮 {cards.esc(saved['video_title'])} {done}"
        await _deferred(interaction, text)

    @app_commands.command(name="upload", description="Upload a clip to YouTube when its turn comes")
    @app_commands.describe(clip="The clip to upload")
    @app_commands.autocomplete(clip=clip_choices)
    async def upload(interaction: discord.Interaction, clip: str) -> None:
        await queue_upload(interaction, clip.strip() or "-")

    @app_commands.command(name="uploads", description="Show what waits to go up on YouTube, and when")
    async def uploads(interaction: discord.Interaction) -> None:
        await show(interaction, "uploads")

    tags_group = app_commands.Group(name="tags", description="Add or remove a clip's hashtags")

    async def _change_tags(interaction, clip_id: str, tags: str, add: bool) -> None:
        async def text():
            wanted = clean_hashtags(tags)
            if not wanted:
                return "❌ Give at least one hashtag."
            try:
                now = (await api().get_clip(clip_id.strip() or "-"))["hashtags"]
                have = {t.lower() for t in now}
                if add:
                    new = now + [t for t in wanted if t.lower() not in have]
                    if len(new) > MAX_HASHTAGS:
                        return f"❌ That would be {len(new)} hashtags; the most is {MAX_HASHTAGS}."
                else:
                    gone = {t.lower() for t in wanted}
                    if not gone & have:
                        return f"❌ It doesn't have those. Its hashtags: {' '.join(now) or 'none'}"
                    new = [t for t in now if t.lower() not in gone]
                saved = await client.save_clip(clip_id.strip(), {"hashtags": new})
            except ApiError as exc:
                return clip_problem(exc)
            return f"🏷 **{cards.esc(saved['title'])}**: {' '.join(saved['hashtags']) or 'no hashtags'}"
        await _deferred(interaction, text)

    @tags_group.command(name="add", description="Add hashtags to a clip")
    @app_commands.describe(clip="The clip", tags="Hashtags, separated by spaces")
    @app_commands.autocomplete(clip=clip_choices)
    async def tags_add(interaction: discord.Interaction, clip: str, tags: str) -> None:
        await _change_tags(interaction, clip, tags, add=True)

    @tags_group.command(name="remove", description="Remove hashtags from a clip")
    @app_commands.describe(clip="The clip", tags="Hashtags, separated by spaces")
    @app_commands.autocomplete(clip=clip_choices)
    async def tags_remove(interaction: discord.Interaction, clip: str, tags: str) -> None:
        await _change_tags(interaction, clip, tags, add=False)

    for command in (menu, clip, edit, tags_group, game, upload, uploads, jobs, cancel, settings_group, channel_group, cache):
        client.tree.add_command(command, guild=guild)
    return client
