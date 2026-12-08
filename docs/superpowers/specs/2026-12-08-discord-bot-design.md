# Discord bot for Vod2Shorts — design

Date: 2026-12-08
Status: approved in conversation (approach A); awaiting doc approval

## Intent

The owner wants to run Vod2Shorts from a **private Discord server**:

- Paste a YouTube or Twitch VOD link and the bot starts processing.
- The bot shows live progress.
- Each finished clip is posted for a quick ✅ keep / ❌ discard review.

Discord is the **quick remote control**: start jobs, triage clips, change
settings. The **web GUI stays the home of the full-quality files**. Kept clips
are downloaded from the GUI and posted to other platforms by hand.

Discord can't carry the full-quality files (per-file upload caps of about
10–20 MB on unboosted servers). That's why the bot posts small previews and
the originals stay on the server.

## Goals

1. **`/clip <link>`:**
   - Downloads a YouTube or Twitch VOD and runs the existing pipeline.
   - Posts one status message and edits it live: downloading %, then each
     pipeline stage.
2. **Clip review:**
   - Each finished clip is posted, best first, with a **reduced-quality
     preview** that fits the server's upload limit, plus its time range,
     score and title/reason.
   - ✅ marks the clip **kept**.
   - ❌ marks it **discarded**, and the backend deletes its files (see
     "Discard grace period").
3. **Vertical versions on ✅:** when the "vertical" setting is on, keeping a
   clip queues an automatic 9:16 version. It shows up in the GUI when done,
   and the bot edits the clip message to say so.
4. **10-day VOD cache:**
   - Downloaded VODs are kept for 10 days (configurable), then deleted by a
     daily cleanup.
   - The same link within that window reuses the file (no re-download).
5. **Settings from Discord:**
   - Server-wide defaults are viewed and changed with slash commands and
     saved across restarts.
   - `/clip` can override some of them for one run.
6. **The GUI shows everything:**
   - Bot-started jobs appear in the GUI's job list.
   - Each clip shows Kept / Discarded / Unreviewed; discarded clips disappear.
   - Job history survives a server restart.

## Non-goals

- Support for multiple Discord servers. One private server only.
- Accounts or login for the web GUI. That stays a known issue (ROADMAP).
- Watching channels for new VODs automatically, or uploading to
  TikTok/YouTube.
- Changing how clips are scored or selected.
- Changing the GUI's own job form. GUI-started jobs keep using the form's
  options, not the bot's saved defaults.
- Changing what GUI URL jobs accept. They still take any yt-dlp URL, don't
  use the VOD cache, and delete their download when the job ends, as today.
  The only change for them is that the download runs in the job thread
  instead of the HTTP request. The YouTube/Twitch check and the cache apply
  to `/api/bot/jobs` only.

## Anti-goals (would count as failure even if it "works")

- **Kept clips are never lost.** A kept clip is never deleted by any
  automatic cleanup.
- **Cleanup never breaks a job.** The VOD cache cleanup never deletes a file
  a queued or running job still needs.
- **No full-quality uploads to Discord.** Only previews go there.
- **Nobody outside the server.** The bot cannot be driven from any guild other
  than the configured one.
- **The GUI keeps working when Discord doesn't.** A Discord outage or a bot
  crash never stops running jobs or the GUI.

## Constraints

- **Existing stack:**
  - Python, Flask web server (`web_server.py`), in-memory `Job` objects with
    SSE logs, and a job-slot semaphore (one pipeline at a time by default).
  - yt-dlp download (`main.download_youtube_video`).
  - `docker-compose.yml` with `app` and `ollama` services.
- **Discord:**
  - Slash commands.
  - Message edits are rate-limited (about 5 per 5 s per channel), so status
    edits must be throttled.
  - Upload limit per guild: `guild.filesize_limit` in discord.py.
- **Twitch:**
  - Sub-only VODs need login cookies.
  - Live streams (not VODs) must be rejected.
- **Testing:** the bot can't be run against real Discord in CI or in this
  sandbox, so its logic must be testable without a Discord connection.

## Approaches considered

**A. Separate bot service that talks to the web server's HTTP API (chosen).**
- The bot is its own process and `docker-compose` service.
- It starts jobs, polls progress, fetches previews and records reviews
  through new authenticated endpoints.
- The web server remains the only place that runs the pipeline and holds
  files.
- Chosen because:
  - a bot crash or Discord outage can't take down jobs or the GUI;
  - it reuses the already-tested job queue.
- Cost: two services, plus a shared API token.

**B. Bot as a thread inside the web server.**
- One process and no new API.
- Rejected:
  - a bot failure can take the GUI down;
  - mixing asyncio with Flask threads inside a 2,500-line module is harder to
    test.

**C. Bot runs the pipeline itself; the GUI reads shared state.**
- Rejected: it duplicates the job runner, and the GUI would need a second way
  to learn about jobs.

## Design

### 1. Persistent store (web server)

Add a small SQLite database, default `data/vod2shorts.db`, set with
`--data-dir`. Docker gets a `./data` volume. The web server is the only
writer; the bot never touches the DB.

**Tables (columns indicative):**
- `jobs`:
  - id, source (`upload`/`gui-url`/`discord`), source_url, video_title, status,
    error, created_at, finished_at, output_dir, config_options (JSON);
  - discord_channel_id, discord_status_message_id (nullable).
- `clips`:
  - **clip_id** (stable UUID), job_id, rank, path, start, end, score, title,
    why_chosen_path, thumbnail_path;
  - review (`unreviewed`/`kept`/`discarded`), reviewed_at, discard_after;
  - vertical_status (`none`/`queued`/`running`/`done`/`failed`),
    vertical_path;
  - discord_message_id (nullable).
- `settings`: key, value (JSON).
- `vod_cache`: cache_key, url, path, size_bytes, downloaded_at, title.

**How the in-memory `Job` and the DB relate:**
- The in-memory `Job` keeps the live parts: log lines, SSE subscribers,
  cancel event.
- The DB holds everything that must outlive a restart.
- At startup, jobs are loaded from the DB so the GUI lists them. Jobs found
  `queued`/`running` were interrupted: mark them `failed` with the error
  "Server restarted while this job was running".

**Stable clip IDs:**
- Clips get a `clip_id`, and all new endpoints address clips by
  `clip_id`.
- Existing index-based GUI endpoints keep working, but deleting by index must
  no longer shift other clips' identities. The DB row is the identity; the
  index is just display order.

### 2. Web server changes

**Downloads move into the job thread.** A URL job is created immediately with
status `queued`. Its first stage, "Downloading", runs yt-dlp:
- A progress hook reports %.
- The VOD cache is checked first.
- This also fixes the ROADMAP item about downloads blocking the HTTP request,
  for GUI URL jobs too.

**Progress is readable without SSE.** `Job` stores its latest
`(stage, total, stage_name, percentage)` from `add_progress`, and the job
detail JSON includes it. The bot polls this.

**New endpoints under `/api/bot/...`, all requiring
`Authorization: Bearer <VOD2SHORTS_API_TOKEN>`:**
- `POST /api/bot/jobs`:
  - Body: `{url, overrides?, discord_channel_id}`.
  - Validates that the URL is YouTube or Twitch, creates the job, returns its
    id.
  - Settings come from the saved defaults merged with the overrides.
- `GET /api/bot/jobs/<id>`: status, progress, error, clips (with clip_id,
  rank, times, score, title, short reason, review, vertical_status).
- `POST /api/bot/jobs/<id>/cancel`
- `GET /api/bot/clips/<clip_id>/preview?max_bytes=N`:
  - Returns an MP4 that is ≤ N bytes.
  - Encoded on demand with FFmpeg: H.264, scaled to at most 480p on the short
    side, bitrate computed from duration and N with a safety margin, AAC
    96 kbps.
  - Cached next to the clip as `<base>_preview.mp4`.
  - If even the lowest sensible bitrate can't fit, returns 413 and the bot
    posts the clip without a video.
- `POST /api/bot/clips/<clip_id>/review`:
  - Body: `{review: "kept"|"discarded"|"unreviewed"}`.
  - Applies the rules below.
  - Returns the new state.
- `PUT /api/bot/clips/<clip_id>/discord-message`: records the message id so
  reactions can be mapped back after a bot restart.
- `GET /api/bot/messages/<discord_message_id>`: looks up the clip for a
  reaction.
- `GET /api/bot/settings` and `PATCH /api/bot/settings`: validated per key.
- `GET /api/bot/cache`: cached VODs, sizes, age.
- `GET /api/bot/queue`: queued and running jobs.

If `VOD2SHORTS_API_TOKEN` is unset, `/api/bot/*` is disabled (returns 503),
so a forgotten token doesn't leave it open.

**GUI (`web/index.html`):**
- Each clip card shows a Kept / Unreviewed badge and a vertical-version link
  when it exists.
- Discarded clips are hidden.
- Jobs list shows source (Discord / GUI).
- Reviewing in the GUI is out of scope.

### 3. Review rules

**✅ keep:**
- Sets `review=kept`.
- Clears any pending discard.
- If the `vertical_on_keep` setting is on and no vertical exists or is
  queued, queues an automatic vertical job (§4).

**❌ discard:**
- Sets `review=discarded` and `discard_after = now + 1 hour`.
- The clip disappears from the GUI immediately.
- A cleanup loop deletes the clip's files after `discard_after`: mp4, srt,
  why-chosen, thumbnail, preview, vertical.

**Discard grace period:**
- Within the hour, ✅ (or removing the ❌) reverses the discard.
- This makes "latest reaction wins" safe against a mis-click.

**Several people reacting (my call):** the review state comes from the
reactions currently on the message, not from the last event. Bot reactions
don't count.
- At least one ✅ present → **kept**. Keep wins, so nobody can lose a clip
  someone else kept.
- Otherwise, at least one ❌ present → **discarded**.
- Otherwise → **unreviewed**.

**How the bot sends it:** on every reaction add or remove, the bot works out
the state from the message's reaction counts (`message.reactions`, minus its
own) and sends that state to the review endpoint. The server only stores the
resulting state; it keeps no per-user data. "Latest reaction wins" applies to
a single user who switches, and the bot removes that user's opposite
reaction when it has Manage Messages.

**Removing the last ✅ with no ❌ present:** returns the clip to `unreviewed`.
A vertical version already made is kept.

**Unreviewed clips (Discord jobs only):** their files are deleted
`cache_days` (default 10) after the job finished. Only the unreviewed clips'
files are deleted. The job folder is removed only once it is empty, and the
job record is then marked `expired`. GUI jobs never expire, since there's no
way to keep a clip from the GUI.

**Kept clips:** never deleted automatically.

### 4. Automatic vertical formatting (fixes `--shorts`)

`pipeline/shorts_formatter.py` is currently an empty stub, so
`python3 main.py --shorts` crashes with `AttributeError`.

Implement `ShortsFormatter.format_clips(config, clips, clip_paths,
transcript)`. For each clip:

1. Run `FacecamRelocator.detect_facecam`.
2. If a facecam is found, use `VerticalFormatter.apply_placement_to_clip`
   with the default canvas layout and animated subtitles from the
   transcript.
3. If none is found, use a no-facecam layout: the full frame fitted to the
   9:16 canvas over a blurred, zoomed copy of itself.
   - `FacecamRelocator.build_blur_fallback_filter` exists, but nothing calls
     it today, and the mini-editor's `use_fallback_fill` flag is never read.
     Wire it in or write the simpler fit-over-blur filter; builder's choice.
4. Write `<base>_vertical.mp4`.

Both callers use it: the CLI's `--shorts`, and the web server's keep-triggered
vertical job. The web server runs these through the existing
vertical-formatting worker thread, or a sibling of it, so they never run
inside a request.

The job's transcript is already saved as `transcript.json` in the job folder.
Load it from there.

**Subtitles (my call):**
- `generate_subtitles` burns static captions into the clip file in place.
- A vertical version made from that file would show two sets of captions.
- So the pipeline keeps a caption-free copy of each clip,
  `<base>_clean.mp4`, before burning. Vertical versions are made from that
  copy, with animated captions.
- The horizontal clip keeps its static captions, as today.
- The clean copy belongs to the clip's file set: deleted on discard or
  expiry, and deleted once the clip's vertical version exists.
- When `burn_subtitles` is off, the clip itself is already clean and no copy
  is made.

### 5. VOD cache

- **Location:** `data/vod_cache/` (under `--data-dir`).
- **Cache key:** the extractor and video id from yt-dlp's info, e.g.
  `youtube_dQw4w9WgXcQ` or `twitchvod_v123456`.
  - Use `extract_info(download=False)` first to get the id.
  - The same VOD reached by different URL forms then hits the cache.
- **Quality:** the cached file is downloaded at the requested quality. A
  later request for higher quality re-downloads and replaces it; lower
  quality reuses it.
- **Expiry:**
  - Files are deleted `cache_days` after **download**.
  - A daily cleanup runs; it also runs once at startup.
  - A file referenced by a queued or running job is skipped and retried on
    the next run.
- **No end-of-job deletion:** cached VODs are not removed by the
  end-of-job "delete uploaded source" step. That step still applies to GUI
  uploads.
- **Rejected sources:**
  - Live streams (`is_live`).
  - Playlists.
  - Anything not YouTube or Twitch. Allowed extractors: `youtube`,
    `twitch:vod`, and Twitch highlights if yt-dlp exposes them as VODs.
- **Optional cookies:** a `YTDLP_COOKIES_FILE` env var holds a path to a
  Netscape cookies file. It is passed to yt-dlp for sub-only Twitch VODs and
  age-gated YouTube.

### 6. Settings

Server-wide, stored in `settings`, validated server-side.

| Key | Values | Default |
|---|---|---|
| `top_n` | 1–20 | 5 |
| `whisper_model` | tiny/base/small/medium/large | base |
| `language` | `auto` or a 2-letter code | auto |
| `llm_enabled` | bool | false |
| `llm_model` | string (must be pulled in Ollama) | llama3.2:1b |
| `download_quality` | 360/480/720/1080 | 720 |
| `vertical_on_keep` | bool | true |
| `cache_days` | 1–60 | 10 |

`/clip` overrides: `clips` (top_n), `quality`, `llm`.

Options not in this table use the `Config` defaults, including
`burn_subtitles=True`. The table's defaults replace `Config`'s for bot jobs
(for example, `top_n` 5 and `llm_model` llama3.2:1b).

### 7. The bot (`bot/` package, run with `python -m bot`)

**Library:** discord.py 2.x.

**Intents:** `guilds` and `guild_reactions`. Both are non-privileged, so no
message-content intent is needed.

**Configuration (env):**
- `DISCORD_TOKEN`
- `DISCORD_GUILD_ID`
- `VOD2SHORTS_API_URL`, default `http://app:6800`
- `VOD2SHORTS_API_TOKEN`
- optional `DISCORD_CHANNEL_ID`: restricts `/clip` to one channel.

**Guild lock:**
- Commands are synced to `DISCORD_GUILD_ID` only (instant sync).
- The bot ignores interactions and reactions from any other guild.
- It leaves any other guild it's added to.

**Commands:**
- `/clip link:<url> [clips] [quality] [llm]`:
  1. Replies with a status message.
  2. Creates a thread from it named after the VOD title. My call, to keep
     the channel tidy.
  3. Clips are posted in that thread.
- `/jobs`: queue and running jobs.
- `/cancel job:<id or autocomplete>`
- `/settings`: shows all settings.
- `/settings set key:<choice> value:<text>`
- `/cache`: lists cached VODs, total size, days left.

**Progress loop (per job):**
- Poll `GET /api/bot/jobs/<id>` every 3–5 s.
- Edit the status message only when the text changes, at most once per 5 s.
- Show:
  - stage name and %, as a text bar;
  - queue position while queued;
  - total elapsed time.
- On done, post each clip in rank order:
  - preview attachment, fetched with
    `max_bytes = guild.filesize_limit - 512 KiB`;
  - time range and duration, score, the LLM title if any, and a
    one-line reason;
  - the bot adds ✅ and ❌ reactions itself;
  - then record the message id with the server.
- On fail or cancel, edit the status with the error.

**Example clip post:**

```
🎬 Clip 2 of 5 — 10:39 → 11:24 (45s) · score 0.81
"no way he hit that shot from across the map"
[preview.mp4]
✅ keep · ❌ discard
```

**Reactions (`on_raw_reaction_add/remove`, so they work after a bot
restart):**
- Ignore the bot's own reactions.
- Map the message to a clip via the server.
- Apply the latest ✅/❌ event.
- When the other reaction from the same user is still present, remove it.
- Edit the message footer to show the state:
  - ✅ Kept · vertical rendering… / ready
  - ❌ Discarded (files deleted in 1h — react ✅ to undo)
- After a bot restart, jobs it was following are resumed. The server lists
  jobs with a discord channel that haven't finished posting, which needs a
  `clips_posted` flag on the job.

**Testability:** formatting, setting parsing, reaction-to-review mapping and
the progress throttle are pure functions or small classes, tested without
Discord. The API client is tested against the Flask app (test client or a
local server).

### 8. Deployment

`docker-compose.yml` adds a `bot` service:
- Same image.
- Command `python -m bot`.
- Env from `.env`, which is git-ignored. Add `.env.example`.
- `depends_on: app`.
- No volumes needed.

The `app` service gets:
- the `./data` volume;
- `VOD2SHORTS_API_TOKEN`.

New dependency: `discord.py>=2.4` in `requirements.txt`.

README section: creating the Discord application and bot, the invite URL
scopes (`bot applications.commands`), permissions, and the env vars.

**Bot permissions:**
- Send Messages, Send Messages in Threads, Create Public Threads, Attach
  Files, Add Reactions, Read Message History, Manage Messages.
- Manage Messages is optional; it's used to remove a user's opposite
  reaction.

## Decided in conversation

- Approach A.
- Previews in Discord, full quality only in the GUI.
- ✅/❌ review; ❌ deletes files on the backend.
- Vertical versions only for ✅ clips.
- 10-day VOD cache.
- Settings from the bot, server-wide and persisted.
- Bot jobs visible in the GUI with review state.
- Job history survives restart.
- Private single server; anyone in it may use the bot.
- When done, merge into `main` and push.

## Calls I made (owner can override)

- 1-hour discard grace period.
- Unreviewed clips expire with their job after `cache_days`.
- One thread per job.
- 480p previews.
- Interrupted jobs are marked failed on restart rather than re-run.
- Several reactors: state comes from the current reactions, and ✅ wins.
- Unreviewed-clip expiry applies to Discord jobs only.
- A caption-free copy of each clip is kept, so vertical versions don't get
  doubled captions.
- The YouTube/Twitch check and the VOD cache apply to bot jobs only.
- Cache expiry counts from download, not last use.
- The bot's own `/api/bot` token instead of GUI login.

## Left to the builder

- SQLite access style (plain `sqlite3` with a small repository module is
  enough).
- Exact preview bitrate maths and margin.
- Polling interval.
- Fit-over-blur filter vs reusing `build_blur_fallback_filter`.
- How the GUI badge looks.
- Module layout inside `bot/`.
