# Changelog

## Better clips, mass clip, new web page - December 2026

### Added
- **The Discord bot is worked with buttons:** `/menu` opens a card with pages for
  VODs, the channel, uploads, settings and downloads. A VOD's status is a card
  with a progress bar, its steps, the time left and a Cancel or Try again button.
  Clips have Keep, Discard, Edit and Upload buttons; ✅ and ❌ reactions still
  count, but the bot no longer adds them. It needs the **Embed Links** permission.
- **Up next:** the New batch page lists what the channel clips next. VODs can be
  moved to the top or skipped, and the channel can be paused, also with
  `/channel pause` and `/channel resume`.
- **Editing timed to the joke:** the LLM names the line that makes a bit land. The
  main zoom goes on the end of that line instead of the loudest moment, and a
  second of the silence after it stays in. Without such a line it's the loudest
  moment, as before.
- **Camera moments:** when there's a loud reaction right after the punchline (or
  the peak), the facecam grows for 1.6 seconds, centred on the face and as large
  as the whole face fits. Once per clip at most, never over the opening text, and
  not when no face is seen in it.
- **Frame-looking gets unstuck:** a model that starts repeating a counter it read
  on the screen is stopped and asked once more, instead of leaving that moment to
  be judged without a picture.
- **Neighbouring bits both survive:** a moment is only dropped for a better clip
  when they share more than a quarter of the shorter one, not a single second.
  The list of dropped moments links to the clip that won.
- **Clip a whole channel:** set a YouTube channel on the Settings page, or with
  `/channel set` in Discord to get its clips posted there. New uploads are
  clipped as they come, and past ones (10 months by default) one at a time when
  nothing else is running. "Clip everything again" starts over without
  downloading again.
- **Fewer good moments thrown away:** the LLM first says where the best bit near
  a moment starts and ends, and then rates that cut, instead of rating a rough
  cut. Its scale fits gaming streams, and misheard words or quiet audio don't
  count against a clip. A short clip never grows into the middle of a sentence.
  When few moments are rated good, the best of the rest fill up to half of what
  you asked for, and the VOD's card says so.
- **A clearer New batch page:** one slim bar starts VODs, with everything else
  under Options. Each VOD has a card with what it's doing in numbers, the time so
  far and roughly left, whether it waits for the PC, and problems in plain words.
  Finished ones show their clips, why each other moment was dropped (with a link
  to it in the VOD) and the time per step. This and the log now survive a restart.
- **YouTube uploads:** an Upload button in Ready and under each clip in Discord
  puts a Short in a queue that goes up a few a day, evenly spread over the hours
  you choose (`uploads_per_day`, `upload_hours`, `time_zone`,
  `upload_privacy`, `uploads_paused`). `/uploads` shows the queue.
- **The game's hashtag on every clip:** the LLM works the game out from the VOD's
  title. Correct it per VOD in Review or with `/game`.
- **The LLM sees the clips:** still frames of each candidate are described by a
  model that can look at pictures, and the judge and the title writer read that
  next to the transcript. Jumpscares nobody mentions count, and clips where
  nothing happens are dropped. The LLM looks itself if it can, otherwise the
  new `vision_model` setting does (`gemma4:12b`).
- **More clips from quiet streams:** Whisper hands over 30 seconds of speech at a
  time, which can be minutes of video, and only one moment was looked for in
  each. Transcripts are now split into lines of a few seconds. Silent pauses no
  longer count against a clip, since editing cuts them out, and a clip with a
  real payoff but a so-so opening is kept for you to judge. When nothing is good,
  the LLM's favourite is kept instead of the loudest.
- **Faster scoring:** reasoning models no longer think before every score.
- **Clips that don't end abruptly:** clips are at least 20 seconds (was 15), stay
  through the reaction and follow-ups, end at a real pause and leave a beat
  after the last word. The LLM reads 45 seconds past a cut before choosing its
  end (was 20).
- **New clip picking:** clips start and end on whole sentences around a real
  peak. With the LLM on, it judges whole clips on hook, payoff and whether
  they make sense alone, then writes the text.
- **Edited Shorts:** every clip gets a 9:16 Short before review, with pause
  cuts, a cold open, zooms and key words coloured in the captions, in one
  encode. `edit_style` is `off`, `clean` or `hype`. Your own sounds go in
  `data/sfx/`.
- **Cold opens only when they make sense:** the LLM picks a whole line that a
  stranger understands, or none. They used to be the 1.8 s around the loudest
  moment, often half a sentence. Clips also avoid starting mid-sentence, and
  recorded whooshes replace the generated one. Add your own in
  `data/sfx/whoosh/`.
- **Clips no longer stop mid-story:** a normal voice after a shout doesn't count
  as the end, and a better cut from the LLM is tried for every clip, even when
  it leaves out the loudest moment.
- **Titles that sound like a person:** titles, descriptions, hashtags and the
  on-screen caption are written in a step of their own. The LLM writes six
  titles from the clip's own words and picks one; ones that read like a made-up
  headline are passed over.
- **Faster reruns:** the LLM's scores and the finished pieces of a transcription
  are saved, so only the final judging of clips is done again. First runs are
  faster too: hook detection no longer asks the LLM about lines it then ignores.
- **Mass clip:** paste many links in the web page, or up to 10 in `/clip`.
- **Ready page:** download a folder per kept clip with `short.mp4` and
  `upload.txt`, and mark clips as uploaded.
- **Editing clip text** in the web page or with `/edit` and `/tags` in
  Discord; each side shows the other's changes.
- **Facecams are found by themselves:** a small face detector looks for the
  camera in every clip. The old check only worked on a black background, so
  Shorts were made without the camera on top.
- **Facecam box:** mark the camera by hand and make the Short again.
- **GPU transcription:** set `WHISPER_URL` to a Whisper server on another
  machine. `/settings show` and the Settings page show it.
- **Idle Hands:** with the `idle_hands` setting on, jobs use the PC's GPU only
  during a turn and give way when paused. Set `IDLE_HANDS_ADDRESS` and
  `IDLE_HANDS_KEY`.
- **Idle Hands' Ollama address** works as `OLLAMA_HOST`: LLM calls wait their
  turn there, however long it takes, and are asked again if they're cut off.
- **Transcribing on the Windows PC without Docker:** with `whisper_on_pc` on,
  Idle Hands runs faster-whisper on the PC's graphics card. The first job sets
  it up there.
- Docker keeps Whisper models and transcripts in `data/cache/`, so a rebuild
  doesn't lose them.

### Changed
- A failed VOD download is tried again: short hiccups within seconds, then the
  whole download after 10 seconds, 1 minute and 5 minutes, carrying on where it
  stopped. Private or removed videos still fail at once.
- Quicker Docker builds: one image for the app and the bot, no compilers, and a
  pinned base image, so a rebuild only redoes what changed. yt-dlp can be
  updated by itself.
- Scoring a long video takes seconds instead of half an hour or more, with far
  less memory. Pitch now counts towards the excitement score; before, it always
  failed and was left out.
- The web page is rebuilt as New batch, Review, Ready and Settings. It shares
  its saved settings and downloaded VODs with the Discord bot.
- `main.py --shorts` uses the new editing, with `--edit-style`.
- A file FFmpeg can't read gives a one-line error instead of its full output.

### Removed
- `vertical_on_keep` (Shorts are always made; `edit_style` replaces it), and
  the web page's mini-editor, clip spacing, minimum text score and tail
  padding options.

## Pick a downloaded VOD - December 2026

### Added
- `/clip cached:` starts a job from a VOD that's already on the server,
  picked from an autocomplete list, without probing or downloading the
  link again. `/cache` and the list also show video files in
  `data/vod_cache/` that the cache index doesn't know about.

## Remote Ollama, public bot replies - December 2026

### Removed
- The `ollama` and `ollama-init` services and the `ollama_models/` folder
  from docker-compose. LLM scoring now uses an Ollama server you run
  elsewhere: set `OLLAMA_HOST` in `.env`. Scoring stays off by default.

### Changed
- Bot replies (`/jobs`, `/settings`, `/cache`, `/cancel`, errors, and the
  "started a job" note from `/clip`) are visible to everyone in the channel
  instead of only to the person who ran the command.

## Discord bot - December 2026

### Added
- **Discord bot** (`python -m bot`) for a private server: `/clip` a YouTube
  video or Twitch VOD, watch live progress, review clips with ✅ / ❌, change
  settings with `/settings`, see `/jobs` and `/cache`. See the README's
  "Discord bot" section.
- **Review rules:** ✅ keeps a clip forever and renders a 9:16 version;
  ❌ deletes its files after an hour (✅ undoes it); unreviewed clips of bot
  jobs are deleted after `cache_days`. Discarded clips are hidden in the web
  UI, kept ones get a badge.
- **VOD cache:** bot downloads are kept in `data/vod_cache/` for
  `cache_days` (default 10) and reused.
- **Discord previews:** small H.264 copies sized to the server's upload
  limit. Full quality stays on the server for the web UI.
- **Token-protected bot API** under `/api/bot`, off unless
  `VOD2SHORTS_API_TOKEN` is set.
- **Job history persists** in `data/vod2shorts.db` (`--data-dir`). Jobs
  that were running when the server stopped are marked failed.
- docker-compose `bot` service, `./data` volume and `.env.example`.

### Changed
- **Link imports download inside the job** with progress, instead of inside
  the HTTP request, so long downloads no longer time out the browser.

### Fixed
- **`--shorts` crashed**: the Shorts formatter was an empty stub. It now
  makes the vertical version from a caption-free copy of the clip (so
  captions aren't burned in twice), with facecam detection and a blurred
  background when there's no facecam.
- **Animated captions were invisible** in vertical renders: ASS `\t()`
  animation times were written in centiseconds instead of milliseconds.

## Cleanup and fixes - December 2026

### Removed
- Completed Kiro specs (`video-highlight-generator`, `mini-video-editor`),
  per-task `TASK_*_SUMMARY.md` notes, `docs/archive/`, a duplicate
  `VERTICAL_FORMATTING_BUGS_AND_FIXES.md`, a stray sample report and a manual
  test script. All of it remains in git history. Unfinished items moved to
  [ROADMAP.md](ROADMAP.md).
- Tracked `__pycache__` and `.DS_Store` files; `.gitignore` now covers media,
  outputs, uploads, caches and virtualenvs.

### Fixed
- **Deleting a clip in the web UI** always failed with a 500 error. It now
  also removes the clip's vertical version.
- **Re-running a job** accepted any file path from the client, and finished
  jobs delete their source video, so a crafted request could delete any file
  the server could write. Re-run paths must now be inside the uploads folder.
- **Web jobs overwrote each other's clips**: every job wrote to the same
  folder. Each job now gets `<output>/<video name>_<job id>/`.
- **Several jobs at once could exhaust RAM/CPU.** Jobs now queue and run one
  at a time by default (`--max-concurrent-jobs`).
- **Transcript cache never hit** because its key included the per-run temp
  WAV path and its mtime. It is now keyed by audio content, model and language.
- **Silence trimming desynced audio and video** and could cut clips at a
  mid-clip pause. Edge silence is now detected first and the clip window is
  adjusted before encoding.
- The openai-whisper fallback dropped word timestamps.
- Emotion boost could push audio scores above 1.0.
- Thumbnails and the editor's horizontal preview 404'd for clips saved
  outside the default output folder.
- Vertical formatting wrote its temporary `.ass` subtitle files into the
  output folder; they now go to a private temp dir that is always removed.
- Removed the `PYTHONHTTPSVERIFY=0` fallback that disabled TLS verification.
- Job work directories are now cleaned up when a job fails, not only on success or cancellation.

### Changed
- `requirements.txt` holds runtime dependencies only. Test tools moved to
  `requirements-dev.txt`; PyTorch-based extras to `requirements-optional.txt`.
- The semantic-dedup model is loaded once and reused.

---

## Documentation cleanup - May 2026

Implementation notes were moved to `docs/archive/` (since deleted; see git
history).

---

## Project status

### Current system
The video highlight generator uses a multi-phase scoring system:
1. **Phase 1 (Local)**: Text + audio scoring on all segments
2. **Phase 2 (LLM)**: Quality refinement on top candidates
3. **Clip Selection**: Expansion, overlap handling, boundary refinement
4. **Vertical Formatting**: 9:16 conversion with facecam detection
5. **Subtitle Burning**: Animated captions with word-level timing

### Active documentation
- `README.md` - Main project documentation and setup guide
- `CLI_CHEATSHEET.md` - Command-line reference
- `docs/ROADMAP.md` - Planned work, ideas from other tools, known issues
- `.kiro/specs/clip-selection-improvements/` - Detailed plan for clip-selection work
