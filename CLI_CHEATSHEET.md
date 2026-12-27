# CLI Cheat Sheet — Video Highlight Generator

---

## main.py — Command-line pipeline

```
python3 main.py [input_video] [options]
python3 main.py --url <youtube_url> [options]
```

---

### Input

**`input_video`** *(positional)*
Path to a local video file. Omit when using `--url`.

**`--url URL`**
Download a YouTube video and run the full pipeline on it automatically.

**`--quality 360|480|720|1080`** *(default: 720)*
Max resolution for YouTube downloads. Lower = faster download and processing.
`480` is a good balance for long streams.

---

### Output

**`--output-dir DIR`** *(default: `<video_folder>/highlights`)*
Directory where clips, SRT files, and why-chosen reports are saved.

**`--no-subtitles`**
Skip burning subtitles into the video. SRT files are still written alongside
each clip. Use this during testing — subtitle burn-in is the slowest step.

**`--shorts`**
Also make an edited 9:16 Short (`*_vertical.mp4`) from each clip, with facecam
detection and word-by-word captions.

**`--edit-style off|clean|hype`** *(default: `clean`)*
How `--shorts` edits. `off`: layout and captions only. `clean`: pause cuts, a
cold open and zooms. `hype`: also shake and a boom on the peak.

**`--no-trim-silence`**
Keep silent lead-in/tail. By default, silence at the edges of a clip is trimmed
from the clip window before it is encoded (never below the minimum clip length).

**`--clip-tail-padding SECONDS`** *(default: 1.5)*
Seconds of video kept after the last word of a clip.

---

### Transcription

Set `WHISPER_URL` to transcribe on a GPU machine (see the README).

**`--whisper-model tiny|base|small|medium|large`** *(default: `base`)*
Whisper model size. Larger models are more accurate but slower to run.

```
tiny   →  75 MB   fastest, lower accuracy
base   → 145 MB   good default
small  → 465 MB   noticeably better accuracy
medium → 1.5 GB   high accuracy
large  →   3 GB   best accuracy, slow on CPU
```

**`--language CODE`** *(default: `auto`)*
Transcription language, e.g. `en`, `es`, `fr`.

**`--no-cache`**
Ignore the cached transcript and transcribe again. Transcripts are cached in
`~/.cache/local-clipper`, keyed by the audio content, Whisper model and
language, so re-running the same video (even from a different path) skips
transcription.

---

### Clip selection

**`--top-n N`** *(default: 5)*
Number of highlight clips to generate.

**`--keywords KW [KW ...]`**
Space-separated keywords that boost segment scores. Replaces the built-in
keyword list entirely. Wrap multi-word phrases in quotes.

```bash
--keywords clutch insane "no way" "let's go" "oh my god"
```

**`--creator-id ID`**
Load a creator profile (e.g. a channel name) to calibrate scoring and LLM
prompts for that creator.

---

### LLM scoring (Ollama)

**`--llm`**
Enable LLM scoring. Adds hook detection and per-window quality scoring.
Requires an Ollama server (`OLLAMA_HOST`) with the model pulled.

**`--llm-model MODEL`** *(default: `llama3`)*
Ollama model name. Must be pulled on the Ollama server (`ollama pull <model>`).

```
llama3.2:1b  →  1.3 GB   fast, minimum viable
llama3.2:3b  →  2.0 GB   good balance
llama3       →  4.7 GB   recommended
mistral      →  4.1 GB   good alternative
```

**`--llm-endpoint URL`** *(default: from `OLLAMA_HOST`, else `http://localhost:11434/api/generate`)*
Ollama API endpoint. Overrides `OLLAMA_HOST` when given.

---

### Quick examples

```bash
# Basic — local file, 5 clips
python3 main.py stream.mp4

# More clips, better transcription
python3 main.py stream.mp4 --top-n 8 --whisper-model small

# YouTube at 480p, 3 clips, no subtitles (fast)
python3 main.py --url https://youtu.be/gzL2xoZLg9I --quality 480 --top-n 3 --no-subtitles

# Full LLM pipeline
python3 main.py stream.mp4 --llm --llm-model llama3.2:3b --top-n 6

# Custom keywords + custom output dir
python3 main.py stream.mp4 --keywords clutch insane "no way" --output-dir ~/clips

# YouTube + LLM, skip subtitles for speed
python3 main.py --url https://youtu.be/gzL2xoZLg9I --llm --llm-model llama3.2:1b --no-subtitles
```

---
---

## web_server.py — Web UI server

```
python3 web_server.py [options]
```

Access the UI at `http://localhost:6800` after starting.

---

**`--port PORT`** *(default: 6800)*
Port to listen on.

**`--host HOST`** *(default: 0.0.0.0)*
Host to bind to. Use `127.0.0.1` to restrict to localhost only. The server has
no login, so only expose it on a network you trust.

**`--uploads-dir DIR`** *(default: ./uploads)*
Where uploaded videos are temporarily stored during processing.

**`--output-dir DIR`** *(default: ./output)*
Default directory for completed clips. Each job gets its own subfolder,
`<DIR>/<video name>_<job id>/`.

**`--max-concurrent-jobs N`** *(default: 1)*
How many pipelines run at once. Extra jobs wait in the queue. Transcription and
encoding are CPU/RAM heavy, so raise this only on a large machine.

**`--no-cleanup-uploads`**
Keep uploaded source videos after a job completes. By default they are
deleted to save disk space.

**`--data-dir DIR`** *(default: ./data)*
Job history and settings (`vod2shorts.db`) and the Discord bot's VOD cache
(`vod_cache/`). Jobs survive a restart; one that was running is marked failed.

---

### Quick examples

```bash
# Default
python3 web_server.py

# Custom port
python3 web_server.py --port 8080

# Localhost only (more secure for local use)
python3 web_server.py --host 127.0.0.1

# Keep uploads for debugging
python3 web_server.py --no-cleanup-uploads

# Custom storage paths
python3 web_server.py --uploads-dir /data/uploads --output-dir /data/clips
```

---
---

## python -m bot — Discord bot

```
python3 -m bot
```

Configured only through environment variables (see below and `.env.example`).
Needs the web server running with the same `VOD2SHORTS_API_TOKEN`.

| Command | What it does |
|---------|--------------|
| `/clip link: [clips 1–20] [quality 360/480/720/1080] [llm]` | Start a job per YouTube or Twitch VOD link (up to 10, separated by spaces) |
| `/clip cached:` | Start a job from an already-downloaded VOD (autocompletes) instead of a link |
| `/edit clip:` | Edit a clip's title, description and hashtags |
| `/tags add\|remove clip: tags:` | Add or remove hashtags |
| `/jobs` | Running and queued jobs |
| `/cancel job:` | Cancel a running or queued job |
| `/settings show` | Show the settings |
| `/settings set key: value:` | Change one (`top_n`, `whisper_model`, `language`, `llm_enabled`, `llm_model`, `download_quality`, `edit_style`, `cache_days`) |
| `/cache` | Cached VODs and days left |

React ✅ to keep a clip (it moves to Ready in the web UI) or ❌ to discard it
(deleted after an hour). Unreviewed clips and cached VODs are deleted after
`cache_days`.

---

---

## Docker Compose

```bash
# Start the web server and the bot (reads .env)
docker compose up -d --build

# Web server only
docker compose up -d app

# View live logs
docker compose logs -f app
docker compose logs -f bot

# Stop
docker compose down
```

---
---

## Environment variables

**`OLLAMA_HOST`**
Your Ollama server (it runs outside this project). `--llm-endpoint` overrides it.
Example: `export OLLAMA_HOST=http://192.168.1.50:11434`

**`OMP_NUM_THREADS`**
CPU thread count for numpy/scipy. Set in `docker-compose.yml`.

**`NUMBA_NUM_THREADS`**
CPU thread count for librosa/numba. Set in `docker-compose.yml`.

**`VOD2SHORTS_API_TOKEN`**
Shared secret for the bot API. The web server only serves `/api/bot` when it
is set; the bot sends it with every request.

**`DISCORD_TOKEN`**, **`DISCORD_GUILD_ID`**
The bot's token and the one server it works in. Required by `python -m bot`.

**`DISCORD_CHANNEL_ID`** *(optional)*
Allow `/clip` in this channel only.

**`VOD2SHORTS_API_URL`** *(default: http://app:6800)*
Where the bot reaches the web server. Use `http://localhost:6800` outside Docker.

**`YTDLP_COOKIES_FILE`** *(optional)*
A cookies.txt passed to yt-dlp for link downloads.
