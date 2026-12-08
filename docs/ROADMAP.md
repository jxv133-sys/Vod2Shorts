# Roadmap

Ideas and open work for Vod2Shorts, highest value first within each section.
Completed work lives in [CHANGELOG.md](CHANGELOG.md); the detailed plan for
clip-selection work is in `.kiro/specs/clip-selection-improvements/`.

---

## 1. Ideas from other clipping tools

How paid and open-source clippers approach the same problem, and what that
suggests for this project. Feature descriptions come mostly from vendor pages
and third-party reviews (late 2026), so treat them as directional.

### Where Vod2Shorts already stands

Many paid features already have a local equivalent here:

| Paid-tool feature | Vod2Shorts today |
|---|---|
| AI moment detection (OpusClip, Vizard, Klap) | Text + audio + spike + emotion scoring, optional Ollama LLM pass |
| Hook detection | `pipeline/hook_detector.py`, applied in the scorer when the LLM is enabled |
| Generated title / description / hashtags | Ollama prompt returns TITLE, DESCRIPTION and TAGS per window |
| Animated word-by-word captions | ASS renderer in `pipeline/animated_subtitle_renderer.py` |
| 9:16 reframe with facecam layout (Klap, Eklipse) | `vertical_formatter.py` with facecam crop/overlay |
| "Why this clip" explanation | `*_why_chosen.txt` reports |

What's different: everything runs locally, there are no per-minute credits,
and VOD length is not capped. Paid tools cap uploads (Submagic's Magic Clips,
for example, at 3 hours) and charge per minute or per clip.

### Proposed features

1. **Chat-replay velocity as a scoring signal** *(biggest win for Twitch VODs)*
   - Eklipse and similar streamer tools combine chat activity with audio
     spikes. That combination matters most for Just Chatting/IRL streams,
     where speech alone is a weak signal.
   - Suggested design:
     - Accept an optional chat JSON from TwitchDownloader's chat export.
       Twitch's API has no bulk VOD-chat endpoint.
     - Bucket messages into 10 s windows.
     - Score each window against the stream's own baseline (z-score or
       ratio to the median), not raw counts.
     - Blend the result in as a new score component, next to `spike` and
       `burst`.
     - Chat lags the moment by a few seconds, so shift the signal back by
       about 5–10 s before blending.
   - Research note: chat alone is noisy, because people chat with each
     other and not only about the stream. Keep it as one signal among
     several.
   - Background:
     - [LIGHTOR (SFU / Microsoft Research)](https://www.microsoft.com/en-us/research/uploads/prod/2020/02/icde20lightor.pdf)
     - [chat-velocity walkthrough](https://dev.to/devil_scrapes/charting-twitch-chat-velocity-hype-curve-analysis-for-esports-vods-5fbc)

2. **A single 0–100 clip score with sub-scores, shown in the UI**
   - OpusClip gives each clip a "virality score" built from hook, flow,
     value and trend, and lets you sort by it.
   - We already compute the parts: text, audio, emotion, hook and LLM.
     Normalise them into one number plus a small breakdown on each clip card,
     and let the web UI sort by it.
   - This matches spec tasks 13 (engagement predictor) and 16 (viral
     potential).
   - As OpusClip's own help pages say, present it as a ranking aid, not a
     prediction.

3. **Subject-tracking reframe, with a blurred-background fallback**
   - The current crop is a fixed window.
   - Open-source clippers such as
     [OpenShorts](https://github.com/mutonby/openshorts) use MediaPipe/YOLO
     face tracking and smooth the crop over time.
   - For clips with no face, they fall back to the full frame scaled down
     over a blurred, zoomed copy of itself. That fallback is an easy first
     step (FFmpeg `split` → `boxblur` → `overlay`).

4. **Render once instead of three times**
   - A vertical clip is currently encoded three times: extract, then
     subtitle burn-in, then vertical formatting. Each pass uses
     `ultrafast`/CRF 23.
   - Build one filter graph (trim → crop/scale → subtitles) and encode once
     at a better preset. That improves quality and saves time.
   - Keep a stream-copy option for quick previews.

5. **Editable captions before burn-in**
   - OpusClip and Submagic let users fix words and timing before export.
   - Whisper mistakes in names and game terms are the most common thing
     people want to fix.
   - The mini-editor could load the clip's word timestamps, allow text
     edits, and re-render.

6. **Speaker diarization (optional)**
   - Tools such as [ClipsAI](https://github.com/ClipsAI/clipsai) use
     WhisperX + pyannote to know who is talking. That helps with
     multi-person podcasts and collab streams.
   - pyannote models are gated behind a Hugging Face token, so this has to
     stay an opt-in extra (`requirements-optional.txt`).

Further reading:
- [OpusClip feature overview](https://www.opus.pro/blog/best-video-clipping-tools)
- [Shotkit OpusClip review](https://shotkit.com/opus-clip-review-ai-viral-shorts/)
- [Submagic / Vizard / Klap for streamers](https://oakgen.ai/blog/submagic-vizard-klap-for-streamers)
- [Eklipse vs Vizard](https://eklipse.gg/compare/eklipse-vs-vizard/) (vendor-written)

---

## 2. Carried over from the removed specs

These were the unfinished tasks in the deleted `video-highlight-generator`
spec. The mini-video-editor spec had no open work: all of task 20's
accessibility sub-tasks were done.

- **Minimum subtitle duration**
  - Word-group entries can last 0.2 s, which is too fast to read.
  - Extend short entries to at least 0.4–0.5 s, without overlapping the
    next entry.
  - Do this both when building word groups and in `serialize_srt`.
- **Readable clip filenames**
  - Change `clip_1_639s.mp4` to `clip_1_10m39s.mp4` in `clip_extractor.py`,
    and update the thumbnail name to match.
  - Optionally add `--output-name-format seconds|timestamp`, defaulting to
    `timestamp`.
- **Progress for the scoring stage in the CLI**
  - The CLI has no progress output during local scoring.
  - Print a line every 10% of segments, e.g.
    `[Scorer] Scoring segments... 150/312`.
- **Show adaptive spacing in CLI output**
  - The adjusted clip spacing is only written to the logger.
  - Also print it, e.g.
    `[ClipSelector] Auto-scaled clip spacing: 300s → 100s`.

---

## 3. clip-selection-improvements spec

Phase 1 and tasks 6–9.3 of Phase 2 are done. Open items, by task number in
`.kiro/specs/clip-selection-improvements/tasks.md`:

- **9.4–9.7 and 10.x — semantic dedup in the pipeline**
  - `pipeline/semantic_dedup.py` exists, and `tests/test_semantic_dedup.py`
    already has unit tests for `deduplicate_semantic`, though 9.4–9.5 are
    still unticked in the spec.
  - `clip_selector.py` doesn't call it yet.
  - It needs an adaptive threshold and has to degrade gracefully when
    `sentence-transformers` isn't installed.
- **12–17**
  - Moving hook-based boundaries into the clip selector.
  - Engagement predictor and viral-potential score (see idea 2 above).
  - LLM boundary validation against pauses.
  - Audio-spike validation.
- **18–20** — performance caching, graceful degradation and structured
  logging.

---

## 4. Known issues

- **Flaky property test**
  - `tests/test_emotion_detector_properties.py::test_emotion_classification_bounds_high_energy_audio`
    fails on a few Hypothesis seeds.
  - Cause: the emotion features use librosa's default 2048-sample frames
    for each 0.5 s window, then min-max normalise across the whole clip.
  - So a steady loud tone produces near-identical windows, which normalise
    to "calm".
  - Fixing it means changing the normalisation, which shifts the tuned
    thresholds. It needs re-tuning on real footage, not a quick patch.
- **No authentication on the web server**
  - It binds to `0.0.0.0` by default and accepts any `output_dir` from the
    client.
  - Fine on a trusted LAN. Otherwise run it with `--host 127.0.0.1` or put
    it behind a reverse proxy with auth.
- **The web UI's own link imports keep no cache**
  - Jobs now persist across restarts (`data/vod2shorts.db`), and bot jobs
    reuse downloads from `data/vod_cache/`.
  - Link jobs started from the web UI still download fresh each time and
    delete the file afterwards. They could share the bot's cache.
- **Discord bot loose ends** (from the final review; none lose kept clips)
  - The "vertical rendering…" footer can stay stuck if rendering takes over
    ~20 minutes or the bot restarts meanwhile. The file is still made.
  - A clip discarded while its vertical is rendering can leave an orphan
    `_vertical.mp4`.
  - If posting a clip's message id to the server fails, a retry can post the
    clip twice. A Discord error while resolving a job's channel stops that
    job's follower, which is retried at every bot restart.
  - The bot's per-message lock table grows for its lifetime.
  - `discord.py>=2.4` allows 2.4.x releases that report a 25 MiB upload
    limit for unboosted servers (the real limit is 10 MiB), which makes
    every preview fall back to text. Pin `>=2.5`.
  - With `--max-concurrent-jobs` above 1: re-downloading a cached VOD at a
    higher quality can delete a file another job is reading if the file
    extension changes, and two preview requests for the same clip share a
    temp file name.
- **Web UI review display**
  - There's a "Kept" badge but no "Unreviewed" one; rank numbers skip
    hidden (discarded) clips; "Download All" includes clips still in their
    one-hour discard grace period.
- **Bot API runs over plain HTTP**
  - Fine inside docker-compose's private network or on one machine. Across
    machines, put the web server behind HTTPS, since the API token is sent
    with each request.
- **Docker image**
  - The Docker image installs `requirements.txt` only, so semantic dedup and
    the openai-whisper fallback are not available in the container.
