# Discord Bot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A private Discord bot that starts VOD jobs from YouTube/Twitch links, posts live progress and previews for ✅/❌ review, while the web GUI holds full-quality files, persisted job history, a 10-day VOD cache and settings.

**Architecture:**
- A new `bot/` service (discord.py) talks only to new token-protected `/api/bot/*` endpoints on the existing Flask server.
- The server gains a SQLite store, a download stage inside the job thread, a VOD cache, preview encoding, review rules, a maintenance loop and keep-triggered automatic vertical rendering.
- The same automatic vertical code implements the missing `ShortsFormatter` that CLI `--shorts` calls.

**Tech Stack:** Python 3.11+, Flask, sqlite3 (stdlib), yt-dlp, FFmpeg, discord.py ≥ 2.4 (brings aiohttp), pytest + hypothesis.

**Spec:** `docs/superpowers/specs/2026-12-08-discord-bot-design.md`

## Global Constraints

**Bot API auth:**
- All `/api/bot/*` endpoints require `Authorization: Bearer <VOD2SHORTS_API_TOKEN>`.
- Unset token → 503. Wrong token → 401.

**Settings, defaults and allowed values:**
- `top_n` 5 (1–20)
- `whisper_model` base (tiny/base/small/medium/large)
- `language` auto (`auto` or 2 lowercase letters)
- `llm_enabled` false
- `llm_model` llama3.2:1b (non-empty string)
- `download_quality` 720 (360/480/720/1080)
- `vertical_on_keep` true
- `cache_days` 10 (1–60)
- `/clip` overrides: `clips` (top_n), `quality`, `llm`.

**Review rules:**
- Discard grace: `discard_after = now + 3600`.
- Unreviewed clips of **Discord** jobs expire `cache_days` after the job finished.
- GUI jobs never expire.
- Kept clips are never deleted automatically.

**Downloads:**
- Bot jobs accept only extractors `youtube` and `twitch:vod`.
- Live streams and playlists are rejected.
- Bot downloads use the VOD cache under `<data-dir>/vod_cache/`, expiring `cache_days` after download, never while a queued or running job uses the file.

**GUI URL jobs:**
- Keep accepting any yt-dlp URL.
- Do not use the cache.
- Delete their download at job end, as today.
- Only change: the download moves into the job thread.

**Previews:**
- H.264, short side ≤ 480 px, AAC 96 kbps, file ≤ `max_bytes`.
- Cached as `<base>_preview.mp4`.
- 413 when they can't fit.

**Clean copies:**
- When `config.keep_clean_copy`, `<base>_clean.mp4` is written before subtitle burn-in.
- Verticals are made from it.
- It is deleted after the vertical exists, or on discard or expiry.

**Discord:**
- Intents `guilds` + `guild_reactions` only.
- Commands synced to `DISCORD_GUILD_ID` only.
- Ignore other guilds and leave them.
- Status edits at most once per 5 s.

**Data paths:**
- Default data dir `./data` (web server flag `--data-dir`).
- DB file `<data-dir>/vod2shorts.db`.

**Commits:** messages end with the session's `Co-Authored-By` / `Claude-Session` lines. Never include model ids.

## Review Focus

1. **A clip too long for the upload limit:** `/preview` returns 413. The bot posts the clip text with no attachment, still with ✅/❌. Test in Task 5 and Task 6.
2. **The same VOD requested twice while the first download is running:** the second request waits on a per-key lock and reuses the file. There's never a half-written file in the cache. Test in Task 3.
3. **Server restart while a Discord job is queued or running:** after restart the job reads `failed` ("Server restarted while this job was running"). The bot, resuming, edits its status to the failure. Test in Task 4.
4. **Twitch channel (live) URL, Twitch clip URL or YouTube playlist URL:** `POST /api/bot/jobs` answers 400 with a readable reason before anything is queued. Test in Task 5.
5. **❌ then ✅ within the hour, and ✅ by one user plus ❌ by another:** the clip ends kept and its files survive the maintenance tick. Test in Task 4 (rules) and Task 6 (count mapping).

---

### Task 1: Automatic vertical formatting (fixes CLI `--shorts`)

**Files:**
- Modify: `config.py`. Add `keep_clean_copy: bool = False`.
- Modify: `pipeline/subtitle_generator.py`
  - Add `clean_copy_path(clip_path: str) -> str`, returning `<base>_clean.mp4`.
  - In `generate_subtitles`, when `config.burn_subtitles and config.keep_clean_copy`, copy the raw clip to `clean_copy_path(raw)` before `_burn_subtitles`.
- Modify: `pipeline/vertical_formatter.py`
  - Add `_build_no_facecam_filter(src_width: int, src_height: int, layout: CanvasLayout) -> str`.
    - Full frame scaled to fit the canvas width.
    - Placed centred over a blurred, zoomed fill of the same frame.
    - Output label `[with_facecam]`, so the subtitle chaining is unchanged.
  - `apply_placement_to_clip` accepts `facecam_region: FacecamRegion | None` and uses the new filter when `None`.
- Replace: `pipeline/shorts_formatter.py`
- Modify: `main.py`. Set `cfg.keep_clean_copy = args.shorts`.
- Test: `tests/test_shorts_formatter.py`

**Interfaces:**
- Produces:
  - `pipeline.shorts_formatter.make_vertical(clip_path: str, output_path: str, config: Config, transcript: Transcript | None, clip_start: float, clip_end: float) -> str`
    - Probes the resolution with ffprobe.
    - Runs `FacecamRelocator().detect_facecam(clip_path, w, h, config)`.
    - Calls `VerticalFormatter().apply_placement_to_clip(...)` with `compute_canvas_layout(config)` and `settings={"burn_subtitles": transcript is not None, "subtitle_style": config.subtitle_style}`.
    - Returns `output_path`.
    - Raises `ShortsFormattingError` on FFmpeg failure.
  - `ShortsFormatter().format_clips(config, clips: list[Clip], clip_paths: list[str], transcript) -> list[str]`
    - Source per clip: `clean_copy_path(p)` if it exists, else `p`.
    - Output: `<base>_vertical.mp4`.
    - Deletes the clean copy after a successful render.
    - One failed clip is logged and skipped. Raise `ShortsFormattingError` only if all fail.
  - `pipeline.subtitle_generator.clean_copy_path(clip_path: str) -> str`

- [ ] **Step 1: Write failing tests.** Use real FFmpeg on a synthetic 1280×720, 4 s `testsrc` clip with a sine tone, generated in `tmp_path`.
  - `test_clean_copy_path` — `clean_copy_path("/a/clip_1_10s.mp4") == "/a/clip_1_10s_clean.mp4"`.
  - `test_generate_subtitles_keeps_clean_copy_when_enabled` — with `keep_clean_copy=True`, `burn_subtitles=True`, a one-entry transcript:
    - the clean file exists;
    - its size ≠ the burned clip's size.
  - `test_no_clean_copy_by_default` — with default config, no `_clean.mp4` is written.
  - `test_make_vertical_without_facecam_produces_1080x1920` — patch `FacecamRelocator.detect_facecam` to return `None`:
    - the output exists;
    - ffprobe reports 1080×1920;
    - an audio stream is present.
  - `test_format_clips_uses_and_removes_clean_copy`:
    - outputs `<base>_vertical.mp4`;
    - the clean copy is gone afterwards.
  - `test_format_clips_skips_failed_clip`:
    - two clips, the first path missing;
    - returns one path and does not raise.
- [ ] **Step 2: Run** `python -m pytest tests/test_shorts_formatter.py -v` → expect failures (import errors / AttributeError).
- [ ] **Step 3: Implement** the interfaces above.
- [ ] **Step 4: Run** `python -m pytest tests/test_shorts_formatter.py tests/test_subtitle_generator*.py tests/test_vertical_formatter*.py -q` → all pass.
- [ ] **Step 5: Smoke check of the CLI path.** Use `main.run_pipeline` with a mocked transcript (see `tests/test_main.py` patterns) and `shorts_enabled=True`:
  - it returns non-empty `shorts_paths`;
  - add this as `test_run_pipeline_shorts_produces_vertical` in `tests/test_main.py`.
- [ ] **Step 6: Commit.** Message: "Implement automatic vertical formatting; fix --shorts crash".

### Task 2: Persistent store and settings schema

**Files:**
- Create: `settings_schema.py`
- Create: `store.py`
- Test: `tests/test_store.py`

**Interfaces:**
- Produces in `settings_schema.py`:
  - `DEFAULT_SETTINGS: dict[str, Any]` — the values from Global Constraints.
  - `validate_setting(key: str, raw: Any) -> Any`
    - Accepts strings from Discord (`"true"`, `"8"`) and native types.
    - Returns the typed value.
    - `ValueError` with a human-readable message for an unknown key or a bad value.
  - `SETTING_CHOICES: dict[str, list[str] | None]` — choices shown by the bot.
- Produces in `store.py`, `class Store(db_path: str)`:
  - Thread-safe: one `sqlite3` connection, `check_same_thread=False`, guarded by a `threading.Lock`.
  - Creates its tables on init.
  - `save_job(rec: dict) -> None`
    - Upsert by `rec["id"]`.
    - Keys: `id, source, source_url, video_title, video_path, status, error, created_at, finished_at, output_dir, config_options (dict), discord_channel_id, discord_status_message_id, clips_posted (bool)`.
  - `save_clips(job_id: str, clips: list[dict]) -> None`
    - Replaces all clip rows for the job.
    - Each clip dict is stored whole as JSON, minus `why_chosen`, with `clip_id` as primary key.
  - `load_jobs() -> list[dict]` — job recs, oldest first, each with `"clips": list[dict]` in rank order.
  - `get_settings() -> dict` — `DEFAULT_SETTINGS` overlaid with stored values.
  - `update_settings(changes: dict) -> dict`
    - Validates every key first.
    - Stores nothing if any key fails.
    - Returns the full settings.
  - VOD cache:
    - `cache_put(rec: dict) -> None` — rec keys: `key, url, path, title, height, size_bytes, downloaded_at`.
    - `cache_get(key: str) -> dict | None`
    - `cache_list() -> list[dict]`
    - `cache_delete(key: str) -> None`

- [ ] **Step 1: Write failing tests**
  - `test_validate_setting_parses_discord_strings`:
    - `("top_n","8") → 8`
    - `("llm_enabled","yes") → True`
    - `("download_quality","1080") → 1080`
    - `("language","EN") → "en"`
  - `test_validate_setting_rejects`: `ValueError` for `("top_n","0")`, `("top_n","21")`, `("download_quality","900")`, `("whisper_model","huge")`, `("cache_days","61")`, `("nope","1")`.
  - `test_settings_default_and_persist` — update `{"top_n": "8"}`; a new `Store` on the same file returns `top_n == 8` and the other defaults.
  - `test_update_settings_all_or_nothing` — `{"top_n":"8","cache_days":"0"}` raises, and `top_n` is still 5.
  - `test_job_and_clips_round_trip`:
    - save a job plus two clips (ranks 2 and 1);
    - reload in a new `Store`;
    - the fields are equal, clips come back in rank order, and `why_chosen` was not stored.
  - `test_save_clips_replaces` — saving one clip after two leaves one.
  - `test_cache_crud`
  - `test_concurrent_writes_from_threads` — 8 threads × 50 `save_job` calls with no exception; all 400 ids are present.
- [ ] **Step 2: Run** `python -m pytest tests/test_store.py -v` → fail (module missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same → pass.
- [ ] **Step 5: Commit.** "Add SQLite store and settings schema".

### Task 3: VOD fetching with cache, progress and cancel

**Files:**
- Create: `vod_cache.py`
- Modify: `main.py`. `download_youtube_video(url, output_dir, max_height=720, progress_callback: Callable[[int], None] | None = None, cancel_event: threading.Event | None = None) -> str`.
  - Wire a yt-dlp `progress_hooks` entry that reports 0–100.
  - The hook raises `DownloadCancelled` when `cancel_event` is set.
- Test: `tests/test_vod_cache.py`

**Interfaces:**
- Produces in `vod_cache.py`:
  - `class VodRejected(PipelineError)`
  - `class DownloadCancelled(PipelineError)` — defined here; `main.py` imports it.
  - `ALLOWED_EXTRACTORS = {"youtube", "twitch:vod"}`
  - `probe(url: str, cookies_file: str | None = None) -> dict`
    - `yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True, "cookiefile": ...}).extract_info(url, download=False)`.
    - Raises `VodRejected` when:
      - `info.get("_type") == "playlist"`;
      - `info.get("is_live")`;
      - `info["extractor"]` is not in `ALLOWED_EXTRACTORS`;
      - yt-dlp raises (message: "Couldn't read that link: …").
  - `cache_key(info: dict) -> str` — `re.sub(r"[^a-z0-9]", "", info["extractor_key"].lower()) + "_" + re.sub(r"[^A-Za-z0-9_-]", "", str(info["id"]))`.
  - `fetch_vod(url: str, cache_dir: str, store: Store, max_height: int, progress_callback=None, cancel_event=None, cookies_file: str | None = None) -> tuple[str, str]`
    - Returns `(path, title)`.
    - Per-key `threading.Lock`.
    - A hit requires the file to exist and `rec["height"] >= max_height`; a hit reports 100 %.
    - A miss downloads to `<cache_dir>/<key>.part-<uuid>/`, then `os.replace` into `<cache_dir>/<key>.mp4`, then `store.cache_put`.
    - The temp dir is always removed.
  - `expired_entries(entries: list[dict], now: float, cache_days: int, in_use: set[str]) -> list[dict]` — entries with `downloaded_at + cache_days*86400 <= now` whose `path` is not in `in_use`.

- [ ] **Step 1: Write failing tests.** yt-dlp is replaced by a fake `YoutubeDL` class patched into `vod_cache`. Its `extract_info` writes a small file and calls the progress hooks.
  - `test_probe_rejects_live`, `test_probe_rejects_playlist`, `test_probe_rejects_twitch_clip` — extractor `twitch:clips`; the message names the problem.
  - `test_cache_key_examples`:
    - `{"extractor_key":"Youtube","id":"dQw4w9WgXcQ"} → "youtube_dQw4w9WgXcQ"`
    - `{"extractor_key":"TwitchVod","id":"v123"} → "twitchvod_v123"`
  - `test_fetch_downloads_then_hits_cache` — the second call doesn't call download; the path is the same.
  - `test_fetch_redownloads_for_higher_quality` — cached at 480, requested at 720 → downloads.
  - `test_fetch_lower_quality_reuses`
  - `test_concurrent_fetch_same_key_downloads_once` — two threads; the fake download sleeps 0.3 s; download count is 1; both get the same existing path.
  - `test_cancel_during_download` — set `cancel_event` in the progress hook → `DownloadCancelled`; no file in the cache dir; no store entry.
  - `test_expired_entries` — 11-day-old, not in use → expired; 11-day-old, in use → kept; 9-day-old → kept.
  - `test_download_youtube_video_reports_progress` — in `tests/test_main.py` style, with a patched `yt_dlp.YoutubeDL`; the callback receives a final 100.
- [ ] **Step 2: Run** `python -m pytest tests/test_vod_cache.py -v` → fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass. Also run `python -m pytest tests/test_main.py -q`.
- [ ] **Step 5: Commit.** "Add VOD cache with progress and cancellation".

### Task 4: Web server — persistence, download stage, review rules, maintenance, GUI

**Files:**
- Modify: `web_server.py`
- Modify: `web/index.html`
- Test: `tests/test_web_server_persistence.py`. Extend `tests/test_web_server_jobs.py` only where existing behaviour changes.

**Interfaces:**
- Consumes: `Store`, `settings_schema`, `vod_cache.fetch_vod/expired_entries/DownloadCancelled/VodRejected`, `shorts_formatter.make_vertical`, `subtitle_generator.clean_copy_path`.
- Produces in `web_server.py`:
  - `Job` gains:
    - `source: str = "upload"` (`upload` | `gui-url` | `discord`)
    - `source_url: str = ""`
    - `video_title: str = ""`
    - `progress: dict | None = None` (set by `add_progress`: `{"stage","total","stage_name","percentage"}`)
    - `finished_at: float = 0.0`
    - `discord_channel_id: str = ""`
    - `discord_status_message_id: str = ""`
    - `clips_posted: bool = False`
  - Module globals:
    - `DATA_DIR: Path`
    - `_store: Store | None = None` (`None` → persistence disabled; keeps old tests valid)
    - `init_store(data_dir: Path) -> None`
  - `_persist(job: Job) -> None` — no-op if `_store is None`.
    - Called on create, each status change, on done (with clips), on review change and on clip removal.
  - `_load_jobs_from_store() -> None`:
    - registers `Job`s from the DB;
    - `queued`/`running` become `failed` with `error="Server restarted while this job was running"`;
    - `why_chosen` is re-read from `report_path`.
  - `_create_url_job(url: str, source: str, options: dict, discord_channel_id: str = "") -> Job`
    - Creates and starts a job whose first stage downloads:
      - `source="discord"` → `fetch_vod` into `DATA_DIR/vod_cache`;
      - `"gui-url"` → `download_youtube_video` into `UPLOADS_DIR`.
      - Both pass `os.environ.get("YTDLP_COOKIES_FILE") or None` as the cookies file (yt-dlp `cookiefile`).
    - Sets `job.video_path`, `video_title` and the job folder (`_job_folder_name`) after the download.
    - `create_job`'s `youtube_url` branch now calls this and returns 201 immediately.
  - Clip dicts in `result_clips` gain:
    - `clip_id` (uuid4 hex)
    - `rank`
    - `title` (LLM title of the clip's best-scoring segment, else `""`; same lookup as `report_generator`)
    - `review="unreviewed"`, `reviewed_at=0.0`, `discard_after=0.0`
    - `vertical_status="none"`, `vertical_path=None`
    - `discord_message_id=""`
  - Bot jobs set `config.keep_clean_copy = True`.
  - `_find_clip(clip_id: str) -> tuple[Job, dict] | None`
  - `set_clip_review(clip_id: str, review: str, now: float) -> dict` — applies spec §3 and returns the clip:
    - kept → clears `discard_after`; queues a vertical if `settings.vertical_on_keep` and `vertical_status in ("none","failed")`;
    - discarded → `discard_after = now + 3600`;
    - unreviewed → clears `discard_after`.
  - `_queue_vertical(job: Job, clip: dict) -> None`
    - Runs on a dedicated single worker thread.
    - Sets `queued` → `running` → `done`/`failed` and `vertical_path`.
    - Loads `transcript.json` from the job folder.
    - Removes the clean copy on success.
  - `_delete_clip_files(clip: dict) -> list[str]`
    - Removes `.mp4, .srt, _why_chosen.txt, _thumb.jpg, _preview.mp4, _clean.mp4, _vertical.mp4`.
    - Reused by the existing `delete_clip` endpoint.
  - `maintenance_tick(now: float) -> dict` — returns counts `{"discarded": n, "expired": n, "vod_cache": n}`:
    1. Delete discarded clips past `discard_after`.
    2. Delete unreviewed clips of discord jobs with `finished_at + cache_days*86400 <= now`; mark a job `expired` when no clips remain and remove its empty folder.
    3. VOD cache expiry via `expired_entries`, with `in_use` = `video_path` of queued/running jobs.
  - `_maintenance_loop` daemon thread: runs `maintenance_tick` at start, then every 600 s.
  - `JobStatus.EXPIRED = "expired"`
  - `_job_detail` adds `source`, `source_url`, `video_title`, `progress`, and per clip `clip_id, review, vertical_status, vertical_url` (the existing download route with `?vertical=1`; `download_clip` honours it).
  - `main()` gains `--data-dir` (default `./data`) and calls `init_store`, `_load_jobs_from_store`, and starts the maintenance thread.
  - Bot jobs never delete their source at job end (`CLEANUP_UPLOADS` applies only when `job.source != "discord"`).
- GUI (`web/index.html`), clip cards:
  - hide `review == "discarded"`;
  - show a "Kept" badge;
  - show a "Vertical" download link when `vertical_status == "done"`.
- GUI, job list: shows "Discord" for `source == "discord"`.

- [ ] **Step 1: Write failing tests** in `tests/test_web_server_persistence.py`. The fixture sets `web_server._store = Store(tmp_path/"db")`, patches dirs and replaces the job runner.
  - `test_job_persists_and_reloads` — a done job with 2 clips; clear `_jobs`; `_load_jobs_from_store()` → the job is back with 2 clips and `why_chosen` text.
  - `test_running_job_marked_failed_on_reload` — Review Focus 3.
  - `test_gui_url_job_returns_immediately` — patch `download_youtube_video` to block on an event; `POST /api/jobs` with `youtube_url` returns 201 in < 1 s with status `queued`.
  - `test_discord_job_download_stage_sets_title_and_folder` — patch `fetch_vod` to return `(path, "My VOD")`, run the real `_execute_pipeline` with the later stages patched out:
    - `video_title == "My VOD"`;
    - the output dir basename starts with `My_VOD_`.
  - `test_discord_job_keeps_cached_source` — after the job ends, the source file still exists.
  - `test_review_rules` — keep→discard→keep: `discard_after` is set then cleared, and the final state is kept.
  - `test_keep_queues_vertical_once` — patch `make_vertical`; two keeps → one call; `vertical_status == "done"`.
  - `test_keep_does_not_queue_vertical_when_setting_off`
  - `test_maintenance_deletes_discarded_after_grace` — at now+3599 the files exist; at now+3601 they're deleted and the clip is removed.
  - `test_maintenance_never_deletes_kept` — a discord job 30 days old: kept clip files remain; unreviewed are deleted.
  - `test_maintenance_skips_gui_jobs` — a GUI job 30 days old with unreviewed clips: untouched.
  - `test_maintenance_vod_cache_respects_in_use`
  - `test_job_detail_exposes_review_and_progress`
  - `test_delete_endpoint_removes_preview_and_clean_copy`
- [ ] **Step 2: Run** `python -m pytest tests/test_web_server_persistence.py -v` → fail.
- [ ] **Step 3: Implement the server changes.**
- [ ] **Step 4: Implement the GUI changes.** Then load `/` with Playwright against a running server that has a fake done job with one kept, one discarded and one unreviewed clip. Assert 2 cards, a "Kept" badge, and no console errors.
- [ ] **Step 5: Run** `python -m pytest tests/test_web_server*.py tests/test_mini_editor*.py -q` → all pass.
- [ ] **Step 6: Commit.** "Persist jobs, move downloads into jobs, add review rules and cleanup".

### Task 5: Bot API endpoints and previews

**Files:**
- Create: `preview.py`
- Create: `bot_api.py`
- Modify: `web_server.py`. Register with `app.register_blueprint(create_bot_blueprint(sys.modules[__name__]))` at module end, so it works whether the module runs as `__main__` or is imported.
- Test: `tests/test_bot_api.py`, `tests/test_preview.py`

**Interfaces:**
- Produces in `preview.py`:
  - `class PreviewTooLarge(Exception)`
  - `make_preview(clip_path: str, max_bytes: int, out_path: str) -> str`
    - total kbps = `max_bytes*8*0.92/duration/1000`; video = total − 96.
    - Video < 150 kbps → `PreviewTooLarge`.
    - Encode `-vf scale=-2:'min(480,ih)' -c:v libx264 -preset veryfast -b:v {v}k -maxrate {v}k -bufsize {2v}k -c:a aac -b:a 96k -movflags +faststart`.
    - If the result is > `max_bytes`, retry once at 80 %, then raise.
    - Reuse an existing `out_path` if it is ≤ `max_bytes`.
- Produces in `bot_api.py`:
  - `create_bot_blueprint(server) -> Blueprint`, mounted at `/api/bot`.
  - Token check per Global Constraints, using `hmac.compare_digest`.
  - Routes:
    - `POST /jobs`
      - JSON body: `{url, channel_id, overrides: {clips?, quality?, llm?}}`.
      - Runs `vod_cache.probe` synchronously: 400 with `{"error": msg}` on `VodRejected`.
      - Merges overrides via `validate_setting`.
      - Calls `server._create_url_job(url, "discord", options, channel_id)`.
      - Returns 201 `{job_id}`.
    - `GET /jobs/<id>` — `{job_id, status, error, video_title, progress, queue_position, created_at, finished_at, clips:[{clip_id, rank, start, end, duration, score, title, reason, review, vertical_status, discord_message_id}], clips_posted, discord_channel_id, discord_status_message_id}`.
      - `reason` is the first line of the report's "why" section, or `""`. The builder picks the parse; keep it ≤ 200 chars.
    - `GET /jobs?following=1` — discord jobs not yet `clips_posted`, or still queued/running.
    - `PUT /jobs/<id>/discord` — `{channel_id, status_message_id}`.
    - `POST /jobs/<id>/posted`
    - `POST /jobs/<id>/cancel`
    - `GET /clips/<clip_id>/preview?max_bytes=N` — `send_file` mp4; 413 on `PreviewTooLarge`; 400 if N < 1 MB.
    - `POST /clips/<clip_id>/review` — `{review}` → `server.set_clip_review(...)`.
    - `PUT /clips/<clip_id>/discord-message` — `{message_id}`.
    - `GET /messages/<message_id>` — `{job_id, clip_id, review}`, or 404.
    - `GET /settings`, `PATCH /settings` — 400 with the `ValueError` text.
    - `GET /cache` — `[{title, url, size_bytes, downloaded_at, expires_at}]` plus `total_bytes`.
    - `GET /queue` — queued and running jobs with positions.

- [ ] **Step 1: Write failing tests.** `tests/test_preview.py` uses a real FFmpeg 10 s 1280×720 clip:
  - `test_preview_fits_limit` — with `max_bytes=1_000_000`, file size ≤ limit and height ≤ 480.
  - `test_preview_too_large_raises` — a 600 s duration (make with `-t 600 -f lavfi color` at a tiny size so it's fast) with `max_bytes=1_000_000` → `PreviewTooLarge`.
  - `test_preview_reuses_existing`
- [ ] **Step 2:** `tests/test_bot_api.py` uses the Flask test client, a token set through monkeypatched env, and `_store` in tmp:
  - `test_requires_token` — no header → 401; token unset → 503.
  - `test_create_job_rejects_live_and_playlist` — patch `probe` to raise `VodRejected("That's a live stream…")` → 400 with the message; no job registered.
  - `test_create_job_applies_overrides` — `clips: 3` → `config.top_n_clips == 3`; other options come from the store's settings.
  - `test_create_job_rejects_bad_override` — `quality: 900` → 400.
  - `test_job_view_lists_clips_with_ids`
  - `test_following_lists_unposted_discord_jobs`
  - `test_preview_413_when_too_large` — patch `make_preview` to raise.
  - `test_review_and_message_lookup` — set the message id, look it up, review it as kept, and the state comes back.
  - `test_settings_patch_validation`
  - `test_queue_positions`
- [ ] **Step 3: Run** both files → fail.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run** both files → pass. Then run `python -m pytest -q` → no new failures.
- [ ] **Step 6: Commit.** "Add token-protected bot API and preview encoding".

### Task 6: The Discord bot

**Files:**
- Create: `bot/__init__.py`, `bot/__main__.py`, `bot/config.py`, `bot/api.py`, `bot/format.py`, `bot/reactions.py`, `bot/client.py`
- Test: `tests/test_bot_format.py`, `tests/test_bot_api_client.py`, `tests/test_bot_client.py`
- Modify: `requirements.txt` — add `discord.py>=2.4`.

**Interfaces:**
- `bot/config.py`:
  - `BotConfig(token: str, guild_id: int, api_url: str, api_token: str, channel_id: int | None)`
  - `BotConfig.from_env(env: Mapping[str,str]) -> BotConfig` — `ValueError` naming every missing variable.
- `bot/api.py`:
  - `class ApiError(Exception)` — `status: int`, `message: str`.
  - `class ApiClient(base_url: str, token: str, session: aiohttp.ClientSession)` — async methods mirroring Task 5's routes:
    - `create_job(url, channel_id, overrides) -> str`
    - `get_job(job_id) -> dict`
    - `following() -> list[dict]`
    - `set_job_discord(job_id, channel_id, status_message_id)`
    - `mark_posted(job_id)`
    - `cancel(job_id)`
    - `preview(clip_id, max_bytes) -> bytes | None` (None on 413)
    - `review(clip_id, review) -> dict`
    - `set_clip_message(clip_id, message_id)`
    - `clip_for_message(message_id) -> dict | None` (None on 404)
    - `get_settings() -> dict`
    - `update_settings(changes) -> dict`
    - `cache() -> dict`
    - `queue() -> list[dict]`
- `bot/format.py`:
  - `fmt_time(seconds: float) -> str` — `"10:39"`, `"1:02:03"`.
  - `progress_text(job: dict, now: float) -> str`
    - Title line, then `"Downloading ▓▓▓▓░░░░░░ 40%"`-style bar, or `"Queued (position 2)"`.
    - Elapsed time.
    - The error on failure.
  - `clip_text(clip: dict, total: int) -> str` — the spec's example post format.
  - `review_footer(clip: dict) -> str` — the spec's footer strings.
  - `settings_text(settings: dict) -> str`
  - `cache_text(cache: dict) -> str`
  - `class EditThrottle(min_interval: float = 5.0)` with `ready(text: str, now: float) -> bool` — false for unchanged text or within the interval.
- `bot/reactions.py`:
  - `KEEP = "✅"`, `DISCARD = "❌"`
  - `review_from_counts(keep: int, discard: int) -> str` — counts already exclude the bot's own.
- `bot/client.py`:
  - `build_client(config: BotConfig) -> discord.Client`
    - `app_commands.CommandTree` with `/clip`, `/jobs`, `/cancel`, `/settings` (group: `show`, `set`), `/cache`.
    - All bound to `discord.Object(config.guild_id)`.
    - Intents: `discord.Intents.none()` with `guilds=True` and `guild_reactions=True`.
  - Behaviour:
    - `on_ready`: sync the tree to the guild, leave other guilds, resume `following()` jobs.
    - `on_guild_join`: leave if not the configured guild.
    - Per-job follower task:
      - poll every 4 s;
      - `EditThrottle`;
      - on done, post clips in rank order inside the job's thread;
      - add ✅ ❌;
      - `set_clip_message`, then `mark_posted`.
    - `on_raw_reaction_add/remove`:
      - ignore the bot's own reactions and other guilds;
      - `clip_for_message`;
      - fetch the message;
      - `review_from_counts` from `message.reactions` minus the bot's;
      - `review`, then edit the footer;
      - on add, best-effort removal of the same user's opposite reaction (ignore `Forbidden`).
    - `/clip`:
      - if `channel_id` is set and this is another channel, reply ephemerally with where to use it;
      - `defer`, then `create_job` (an `ApiError` is shown to the user);
      - send the status message, create a thread named after `"VOD"` (renamed when the title is known);
      - `set_job_discord(job_id, thread.id, status_message.id)`;
      - start the follower.
- `bot/__main__.py` — `BotConfig.from_env(os.environ)`, an aiohttp session, `build_client(...).run(token)`.

- [ ] **Step 1: Write failing tests**
  - `tests/test_bot_format.py`:
    - `test_fmt_time`
    - `test_progress_text_downloading` — contains "Downloading" and "40%".
    - `test_progress_text_queued_shows_position`
    - `test_progress_text_failed_shows_error`
    - `test_clip_text_matches_spec_example` — rank 2 of 5, 639→684, score 0.81, title present → the text contains `"Clip 2 of 5 — 10:39 → 11:24 (45s)"` and `"score 0.81"`.
    - `test_review_footer_states` — the three footers.
    - `test_throttle`:
      - first → True;
      - same text → False;
      - new text at +2 s → False;
      - at +5 s → True.
    - `test_review_from_counts` — (1,1)→kept, (0,2)→discarded, (0,0)→unreviewed, (2,0)→kept.
    - `test_config_from_env_reports_missing` — the message names `DISCORD_TOKEN` and `DISCORD_GUILD_ID`.
  - `tests/test_bot_api_client.py`:
    - Starts the real Flask app (`werkzeug.serving.make_server`) on a random port in a thread, with a tmp store, a token, and a fake done job with 2 clips and patched `make_preview`.
    - Runs the `ApiClient` against it with `asyncio.run`.
    - Covers: `get_job`, a `preview` returning bytes, a `preview` returning None on a patched 413, `review`, `clip_for_message` None for an unknown id, `update_settings` raising `ApiError(400)` on a bad value, and a bad token raising `ApiError(401)`.
  - `tests/test_bot_client.py`:
    - `test_build_client_registers_commands_for_guild_only` — `build_client(cfg)` registers exactly `clip, jobs, cancel, settings, cache` on the guild, and none globally.
    - `test_intents_are_minimal` — `client.intents.value == discord.Intents(guilds=True, guild_reactions=True).value`.
- [ ] **Step 2: Run** `python -m pytest tests/test_bot_*.py -v` → fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit.** "Add Discord bot".

### Task 7: Deployment, docs, full verification, merge

**Files:**
- Modify: `docker-compose.yml`
  - `app`: add `./data:/app/data` volume, `VOD2SHORTS_API_TOKEN=${VOD2SHORTS_API_TOKEN}`, optional `YTDLP_COOKIES_FILE`.
  - New `bot` service: `build: .`, `command: ["python3", "-m", "bot"]`, `env_file: .env`, `environment: VOD2SHORTS_API_URL=http://app:6800`, `depends_on: [app]`, `restart: unless-stopped`.
- Create: `.env.example` — every variable, with comments. `.env` is already ignored; verify it.
- Modify: `.gitignore` — add `data/`.
- Modify: `README.md` — a "Discord bot" section:
  - creating the app and bot;
  - invite scopes `bot applications.commands`;
  - permissions from the spec;
  - env vars;
  - commands;
  - review flow;
  - cache and expiry.
- Modify: `CLI_CHEATSHEET.md` — web server `--data-dir`, `python -m bot`, the bot commands.
- Modify: `docs/CHANGELOG.md`, `docs/ROADMAP.md` — mark "non-blocking YouTube import" done; note jobs now persist.

- [ ] **Step 1: Make the docs and compose changes.** `docker compose config` isn't available here; instead parse the YAML with `python -c "import yaml…"` if PyYAML exists. Otherwise check it by reading.
- [ ] **Step 2: Run the full suite in both venvs** (3.13 and 3.11) → only the known flaky emotion test may fail.
- [ ] **Step 3: End-to-end smoke test.**
  - Start the real web server with a token and a tmp data dir.
  - Drive `/api/bot/jobs` with `probe`/`fetch_vod` pointed at a local synthetic video through a test-only monkeypatch script in the scratchpad, plus a fake transcript.
  - Walk the flow: poll until done → fetch a preview under 8 MB → review kept → the vertical appears → review discarded on another clip → `maintenance_tick(now+3601)` deletes it.
- [ ] **Step 4: Commit** on `claude/practical-fermi-6molad` and push.
- [ ] **Step 5: Merge into `main`** (user-approved): `git checkout main && git merge --no-ff claude/practical-fermi-6molad`, run the suite again, `git push origin main`.
