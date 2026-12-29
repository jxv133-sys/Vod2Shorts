# Video Highlight Generator

A self-hosted pipeline that finds the best moments in long videos and turns them into edited 9:16 Shorts, with a title, description and hashtags ready to paste. Paste a list of VOD links in the web page or in Discord, review what comes back, and download a folder per clip. No paid APIs.

## How it works

1. **Audio extraction** — FFmpeg extracts a mono 16kHz WAV from the input video
2. **Transcription** — faster-whisper (CTranslate2) transcribes speech with timestamps
3. **Scoring** — each segment is scored on text (keywords, phrases, punctuation), audio energy and volume spikes, and vocal emotion (librosa)
4. **Picking** — candidates start and end on whole sentences around a loud or high-scoring moment. With an LLM on, it looks at frames of each candidate and judges it on hook, payoff and whether it makes sense alone. For the chosen clips it then writes six titles from what is said, picks one, and adds a description and hashtags. Headline-style titles are passed over
5. **Cutting** — FFmpeg cuts each clip from the source with frame-accurate cuts
6. **Editing** — each clip becomes a 1080×1920 Short in one encode: dead air cut out (a long silence before the big moment keeps its last three seconds), a cold open when one line works as a teaser, a zoom on the punchline with a beat after it, the camera shown large for the reaction, facecam layout, and word-by-word captions with key words coloured (`edit_style`, see below)
7. **Reports** — a `_why_chosen.txt` file is written alongside each clip explaining the selection

### Facecams

Each clip is checked for a facecam: a face that stays in one place. If there is
one, the camera goes on top of the Short and the game fills the rest. If not,
the whole picture is shown over a blurred copy of itself; that includes parts
where the camera fills the screen. When it gets a clip wrong, mark the camera by
hand under **More** on the Review page, for that clip or the whole VOD.

### Editing styles

| `edit_style` | What it does |
|--------------|--------------|
| `off` | 9:16 layout and captions only, no cuts or effects |
| `clean` (default) | Pause cuts, cold open, zooms on the punchline and loud moments, a large camera for the reaction |
| `hype` | Everything in `clean`, plus shake and a bass boom on the peak |

A cold open plays one later line first. The LLM picks it, only whole sentences
that make sense alone count, and most clips have none. Without an LLM there are
no cold opens.

The cut after a cold open gets a whoosh. Clips take turns between the built-in
ones and any you put in `data/sfx/whoosh/` (any file name; `.wav`, `.mp3`, `.ogg`,
`.m4a` or `.flac`). They are all brought to the same loudness, and their loudest
moment lands on the cut.

To use your own boom, save it as `data/sfx/boom.wav` (or `.mp3`).

## Requirements

- macOS (tested on Apple Silicon) or Linux
- Python 3.10+ (the test suite is run on 3.11 and 3.13; the Docker image uses 3.11)
- FFmpeg (Homebrew on macOS, `apt install ffmpeg` on Ubuntu)

## Installation

```bash
# 1. Install FFmpeg
brew install ffmpeg

# 2. Clone the repo
git clone https://github.com/your-username/local-clipper.git
cd local-clipper

# 3. Install Python dependencies
pip3 install -r requirements.txt
```

Optional extras:

```bash
pip3 install -r requirements-dev.txt       # pytest + hypothesis, for running the tests
pip3 install -r requirements-optional.txt  # sentence-transformers, openai-whisper (pulls in PyTorch)
```

## Usage

### GUI (recommended)

```bash
python3 gui.py
```

Opens a window where you can:
- Browse for a video file
- Set options (Whisper model, number of clips, keywords, LLM scoring)
- Watch live progress as each stage runs
- Open output clips and "why chosen" reports directly from the results panel

### CLI

```bash
python3 main.py input.mp4
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--whisper-model` | `base` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large` |
| `--top-n` | `5` | Number of highlight clips to generate |
| `--output-dir` | `<input_folder>/highlights` | Where to save output clips |
| `--keywords` | built-in list | Space-separated words that boost segment scores |
| `--llm` | off | Enable LLM scoring via an Ollama server |
| `--llm-model` | `llama3` | Ollama model name |
| `--shorts` | off | Also make an edited 9:16 Short from each clip |
| `--edit-style` | `clean` | How `--shorts` edits: `off`, `clean` or `hype` |
| `--url` | — | Download a YouTube video with yt-dlp and clip it |

See [CLI_CHEATSHEET.md](CLI_CHEATSHEET.md) for every flag.

**Examples:**

```bash
# Generate 3 clips using the small Whisper model
python3 main.py video.mp4 --top-n 3 --whisper-model small

# Custom keywords
python3 main.py video.mp4 --keywords "insane" "no way" "watch this"

# With LLM scoring (needs an Ollama server, see OLLAMA_HOST)
python3 main.py video.mp4 --llm --llm-model llama3
```

## Output

All files are saved to `<input_folder>/highlights/` by default:

```
highlights/
├── clip_1_120s.mp4          # Rank 1 highlight clip (with subtitles)
├── clip_1_120s.srt          # Subtitle file
├── clip_1_120s_why_chosen.txt  # Score breakdown and transcript
├── clip_2_340s.mp4
├── clip_2_340s.srt
├── clip_2_340s_why_chosen.txt
└── ...
```

Each `_why_chosen.txt` explains:
- Clip timing and duration
- Overall score with ASCII bar charts for audio energy, text interest, and LLM rating
- Which keywords were detected
- The full transcript of the clip

## Whisper model sizes

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| `tiny` | ~10x faster than base | Lower | ~1GB |
| `base` | baseline | Good | ~1GB |
| `small` | ~2x slower | Better | ~2GB |
| `medium` | ~5x slower | High | ~5GB |
| `large` | ~10x slower | Best | ~10GB |

For highlight detection, `base` or `small` is usually the best tradeoff.

## Optional: LLM scoring

With an [Ollama](https://ollama.com) server, an LLM chooses between the
candidate clips and writes their text. Ollama isn't part of this project: point
it at your server with `OLLAMA_HOST` (see [LLM scoring server](#llm-scoring-server)).

```bash
export OLLAMA_HOST=http://YOUR_OLLAMA_SERVER:11434
python3 main.py video.mp4 --llm --llm-model llama3.2:1b
```

---

## Known limitations

- Transcription speed depends on CPU — a 10-minute video takes ~3-5 minutes on Apple Silicon with the `base` model (faster-whisper with int8 quantization)
- Subtitle font uses system fonts (Helvetica/Arial on macOS); falls back to a basic font if none found
- Transcripts are cached in `~/.cache/local-clipper`, keyed by the audio content, Whisper model and language — re-running the same video skips transcription (`--no-cache` forces a fresh run)
- The LLM's scores for a video and the finished pieces of a transcription are kept there too, in `answers.db`, for 30 days after their last use. A rerun reuses them, and a stopped transcription carries on from the last finished piece. The final judging of each clip (its cut, intro and title) is always done anew

---

## Web UI

A browser-based UI is available as an alternative to the CLI and tkinter GUI. It runs a local web server accessible from any machine on your network.

```bash
python3 web_server.py
```

Then open **http://localhost:6800** in your browser.

It has four pages:

- **New batch:** paste any number of links (one per line) and start them all at
  once. **Options** has the settings for this batch, VODs that are already
  downloaded, and video files. They run
  one at a time by default (`--max-concurrent-jobs N` to change). A link that
  fails doesn't stop the others, and has a Retry button.
  Each VOD's card shows what it's doing and roughly how long it still takes, and
  afterwards its clips, why the other moments were dropped, and the time per step.
- **Review:** watch each Short, fix its title, description and hashtags, and
  keep or discard it. Keys: `K` keep, `D` discard, arrows to move, Space to
  play. A discarded clip's files are deleted after an hour; Undo works until
  then. Under **More** you can mark where the facecam is, make the Short again,
  or download the original clip.
  **Game** is worked out from the VOD's title (with the LLM on, or when an earlier
  VOD had the same game) and its hashtag goes first on every clip. Correcting it
  changes all of that VOD's clips that aren't uploaded yet.
- **Ready:** the kept clips. Download all of them, or the ones you select, as a
  zip with a folder per clip:

  ```
  Shorts 2026-12-27.zip
  └── He actually hit that/
      ├── short.mp4
      └── upload.txt      # title, description and hashtags to paste
  ```

  Then mark them as uploaded to clear the list. Or press **Upload** to have them
  put on [YouTube](#youtube-uploads) for you.
- **Settings:** the same saved settings the Discord bot uses, plus advanced
  scoring options kept in your browser.

Edits made here show up on the bot's messages in Discord, and the other way
round.

Job history is saved in `data/vod2shorts.db` (`--data-dir` to move it), so it survives a restart. A job that was running when the server stopped shows as failed. Each job writes to its own folder, `<output-dir>/<video name>_<job id>/`. Uploaded videos are deleted when the job finishes (`--no-cleanup-uploads` to keep them); downloaded VODs are kept for `cache_days`.

---

## Discord bot

A bot for a private Discord server: paste a YouTube or Twitch VOD link, watch
the progress, then keep or discard the clips with buttons. Kept clips stay on the server
in full quality for download from the web UI; the bot only posts small
previews (Discord limits upload size).

### How it works

1. `/clip link:<url>` posts a status message and starts a thread for the job.
   Paste up to 10 links, separated by spaces, to queue them all.
   The status card updates live: a progress bar, each step, the time left,
   how many moments were good, and what went wrong if something did. It has a
   **Cancel** button, and **Try again** when a VOD failed.
2. When the job is done, each clip is posted in the thread in rank order with
   a preview (H.264, at most 480p, sized to fit the server's upload limit),
   its time range, score, title and why it was picked. A clip too long for
   the limit is posted without the video. **Edit** (or `/edit`, `/tags`)
   changes its text and **Upload** queues it for YouTube.
3. Press a button to review:
   - **Keep**: the clip moves to **Ready** in the web UI, where you
     download it. Kept clips are never deleted automatically.
   - **Discard**: the clip's files are deleted an hour later. Press Keep
     within the hour to undo.
   - The last press counts, whoever it's from. Reacting with ✅ or ❌ works
     too; if people's reactions disagree, ✅ wins.
   - Discarded clips disappear from the web UI.

Clips nobody reviews are deleted `cache_days` (default 10) after the job
finished. Downloaded VODs are cached in `data/vod_cache/` for `cache_days`
too, so asking for the same VOD again skips the download. Jobs started from
the web UI are never expired.

Only YouTube videos and Twitch VODs are accepted from the bot. Live streams,
playlists and Twitch clips are refused with a reason.

### Commands

`/menu` is the one to remember: a card with a page each for VODs, the channel,
uploads, settings and downloads, all worked with buttons and menus. The
commands below open the same pages or do one thing directly. Buttons on old
messages keep working after the bot restarts.

| Command | What it does |
|---------|--------------|
| `/menu` | Everything in one place |
| `/clip link: [clips] [quality] [llm]` | Start a job per link (up to 10); the options override the settings for this run |
| `/clip cached: [clips] [quality] [llm]` | Start a job from a VOD that's already downloaded (pick it from the list), with no download |
| `/edit clip:` | Edit a clip's title, description and hashtags in a form |
| `/game vod: name:` | Correct a VOD's game; its hashtag goes on every clip (`none` takes it off) |
| `/upload clip:` | Put a clip in the YouTube upload queue (same as the Upload button under it) |
| `/uploads` | What waits to go up on YouTube, and when |
| `/tags add clip: tags:` / `/tags remove clip: tags:` | Add or remove hashtags |
| `/jobs` | Running and queued jobs |
| `/cancel job:` | Cancel a job (autocompletes) |
| `/channel set link: months:` | Clip every video of a YouTube channel and post the clips here |
| `/channel again delete_old:` | Clip all of its videos again; downloaded VODs are kept |
| `/channel show`, `/channel stop` | How far it has got and what's up next; stop it |
| `/channel pause now:`, `/channel resume` | Take a break; `now` also stops the running VOD and puts it back on top |
| `/settings show` | Every setting and what it does |
| `/settings set key: value:` | Change a setting |
| `/cache` | Cached VODs, total size, days left |

Settings: `top_n` (clips per VOD, 1–20), `whisper_model`, `language`
(`auto` or a 2-letter code), `llm_enabled`, `llm_model`, `vision_model`,
`download_quality` (360/480/720/1080), `edit_style` (`off`, `clean`, `hype`),
`cache_days` (1–60), and those for [YouTube uploads](#youtube-uploads). They are stored on the server and shared with the web UI.

### Setting it up

1. In the [Discord Developer Portal](https://discord.com/developers/applications),
   create an application, open **Bot**, and copy the token (**Reset Token**).
   No privileged intents are needed.
2. Under **OAuth2 → URL Generator**, tick the scopes `bot` and
   `applications.commands`, and these permissions:
   - Send Messages, Send Messages in Threads, Create Public Threads
   - Embed Links (the bot's cards; without it they're plain text)
   - Attach Files, Read Message History
   - Manage Messages (optional: lets the bot remove your old reaction when
     you review with ✅ and ❌ and change your mind)

   Open the generated URL and add the bot to your server. The bot leaves any
   other server it's added to and only answers in yours.
3. Copy `.env.example` to `.env` and fill in `DISCORD_TOKEN`,
   `DISCORD_GUILD_ID` (Developer Mode → right-click your server → Copy
   Server ID), and a random `VOD2SHORTS_API_TOKEN`. Optionally set
   `DISCORD_CHANNEL_ID` to allow `/clip` in one channel only.
4. Start it:

   ```bash
   docker compose up -d --build
   ```

   (`.env` needs Docker Compose 2.24 or newer to be optional; without a
   `.env` the web UI still starts and the bot exits with a message saying
   which variables are missing, then keeps being restarted. To run only the
   web UI, start just that service: `docker compose up -d app`.)

   Without Docker, run both from the repo folder with the same token:

   ```bash
   export VOD2SHORTS_API_TOKEN=...      # same value for both
   python3 web_server.py
   # in another terminal:
   export DISCORD_TOKEN=... DISCORD_GUILD_ID=... VOD2SHORTS_API_TOKEN=...
   export VOD2SHORTS_API_URL=http://localhost:6800
   python3 -m bot
   ```

The bot API (`/api/bot/...`) is off unless `VOD2SHORTS_API_TOKEN` is set on
the web server, and every request needs that token. The bot keeps no state
of its own: restart it any time and it picks up the jobs it was following.

---

## Clipping a whole channel

Set a YouTube channel under **Clip a channel** on the Settings page, or run
`/channel set link:@name` in the Discord channel where the clips should go.

- New uploads and finished streams are found within half an hour.
- Past ones are clipped too, back to the months you choose (10 by default, 0 for
  none). They run one at a time, newest first. New uploads go before them, and
  links you paste go before both.
- Shorts, videos under 3 minutes, members-only videos and videos that already
  have a job are left out.
- When a VOD fails, the next one waits an hour, then longer each time, in case
  the PC is off. After three tries a VOD is skipped. "Run again" on its card
  still works.
- **Up next** on the New batch page shows what comes next. Move a VOD to the top,
  skip it, or pause the channel. A pause lets the running VOD finish, unless you
  press **Stop it now**: then it goes back to the top of the list. Links you
  paste still run during a pause.
- **Clip everything again** (or `/channel again`) starts over with every VOD. The
  downloads stay. Old clips stay too unless you choose to delete them, and ones
  you kept or uploaded are never deleted.
- Nothing new starts with less than 20 GB of free disk space. Lower "Days to keep
  VODs" if past videos fill the disk.

YouTube only shows roughly how long ago a video went up, so the oldest ones may
be a few weeks older than you asked for.

## YouTube uploads

Press **Upload** on a clip in Ready, or under it in Discord, and it joins a queue.
Clips go up one at a time, evenly apart: with 3 a day between 10:00 and 22:00,
there are 4 hours between them. The first one goes up right away if it's within
those hours and the last upload was long enough ago. ✅ still only keeps a clip.

The clip's title, description and hashtags at that moment are used. Discord shows
when it goes up, and gets the link, or the reason it failed. Clips can be taken
out until they start. A failed one stays in Ready to try again.

| Setting | Default | |
|---------|---------|---|
| `uploads_per_day` | 3 | 1–24 |
| `upload_hours` | 10-22 | From and to, on a 24-hour clock |
| `time_zone` | your browser's, when you connect | Like `Europe/London` |
| `upload_privacy` | public | `public`, `unlisted` or `private` |
| `uploads_paused` | false | Holds the queue |

### Setting it up

It uses your own free Google Cloud project, once:

1. In the [Google Cloud console](https://console.cloud.google.com/), create a
   project. Under **APIs & Services → Library**, enable **YouTube Data API v3**.
2. Open **Google Auth Platform** (the consent screen). Give the app a name, choose
   **External**, and under **Audience** press **Publish app** so it says
   *In production*. While it says *Testing*, Google ends the sign-in after a week.
   You don't need to send it in for verification to use it yourself.
3. Under **Clients**, create a client of the type **TVs and Limited Input
   devices**. Other types don't work here.
4. Put its ID and secret in `.env` on the server as `YOUTUBE_CLIENT_ID` and
   `YOUTUBE_CLIENT_SECRET`, and run `docker compose up -d`. Don't post them in
   Discord or commit them.
5. On the web page, open **Settings → YouTube uploads** and set **Who can see
   uploads** to *Only you* for a first test. Press **Connect YouTube**, open the
   address it shows on any device, enter the code and pick your channel. Google
   warns that it hasn't verified the app: that's your own app, so choose
   **Advanced** and continue.
6. Upload one clip, check it in YouTube Studio, then set it to *Everyone*.

The sign-in is kept in `data/youtube.json` on the server. Google allows this kind
of sign-in only with the permission to manage your YouTube videos, not just to
upload; Vod2Shorts only uploads and reads your channel's name. To take the
permission back, use your Google Account's third-party access page.

The web page has no login, so anyone on your network can queue uploads. Keep port
6800 off the internet.

---

## Server Deployment (Docker)

Run the web UI headlessly on a Linux server using Docker Compose.

### Prerequisites

- Docker and Docker Compose installed on the server
- Port 6800 open in your firewall

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/your-username/local-clipper.git
cd local-clipper

# 2. Start the services
docker compose up -d

# 3. Open the web UI
# From the server:  http://localhost:6800
# From another machine: http://<server-ip>:6800
```

The `app` service builds from the local `Dockerfile` and mounts `./uploads`, `./output` and `./data` (job history, settings, VOD cache) as volumes so files persist across restarts. The `bot` service runs the Discord bot from the same image; it reads `.env` (see [Discord bot](#discord-bot)) and does nothing useful without it.

To stop:

```bash
docker compose down
```

To rebuild after code changes:

```bash
docker compose up -d --build
```

If downloads from YouTube or Twitch start failing, get the newest yt-dlp. This
updates only that:

```bash
docker compose build --build-arg YTDLP_REFRESH=$(date +%F) && docker compose up -d
```

---

## LLM scoring server

LLM scoring is optional and off by default. It uses an Ollama server running
elsewhere; this project doesn't install or run Ollama.

- **Docker / bot:** set `OLLAMA_HOST=http://YOUR_OLLAMA_SERVER:11434` in `.env`,
  then turn scoring on with `/settings set key:llm_enabled value:true` (or per
  job with `/clip ... llm:true`).
- **CLI / web server:** `export OLLAMA_HOST=...` before starting, or pass
  `--llm-endpoint http://YOUR_OLLAMA_SERVER:11434/api/generate` to `main.py`.
- **Seeing the clips:** frames of each candidate are described in words for the
  judge and the title writer. `llm_model` does this itself if it can look at
  pictures, which is tried at the start of each job. If it can't, `vision_model`
  does (`ollama pull gemma4:12b`). With neither, clips are judged by sound and
  speech only. Set `vision_model` to `off` to not use a second model.
- Pull the model on the Ollama server first (`ollama pull llama3.2:1b`). A job
  with scoring on is refused with a clear message if the model isn't there.
- The Ollama server must listen on the network (`OLLAMA_HOST=0.0.0.0` in its
  own environment), not only on its localhost.

The model judges whole candidate clips and writes the titles, so a bigger
model gives clearly better picks. Use the largest one your GPU runs well (a
27B model works); the small ones below run without a GPU:

| Model | RAM | Speed | Best for |
|-------|-----|-------|----------|
| `qwen2.5:0.5b` | ~1GB | Very fast | Low-RAM servers |
| `llama3.2:1b` | ~2GB | Fast | **Default** |
| `llama3.2:3b` | ~3GB | Moderate | Better accuracy |
| `phi3.5` | ~3GB | Moderate | Very good instruction following |
| `llama3.1:8b` | ~5GB | Slower | Highest quality |

---

## GPU transcription

Transcribing on the app's CPU is slow. If you have a machine with an NVIDIA
GPU, use it in one of two ways.

### A Windows PC with Idle Hands

Nothing to install on the PC, and no Docker. Set up
[Idle Hands](#sharing-the-pc-with-idle-hands), then turn on **Transcribe on the
PC** on the Settings page, or `whisper_on_pc` with `/settings set`. The audio is
sent to Idle Hands on port 8767, which runs faster-whisper on the graphics card
and sends the words back.

- The first job sets it up on the PC: Python, faster-whisper and the model go
  in one folder, `vod2shorts-whisper`, that belongs to Idle Hands' limited
  user (in its `AppData\Local`, or else in `C:\ProgramData`). That's about 1.5 GB plus the
  model (up to 3 GB for `large`), so that job takes longer. Delete the folder to undo it.
- It needs an NVIDIA GTX 10 series card or newer, with a current driver.
- If the PC can't do it, the job fails and says why; it never switches to the CPU.

### A Whisper server

[Speaches](https://github.com/speaches-ai/speaches)
works out of the box:

```bash
docker run -d --name speaches --restart unless-stopped --gpus=all -p 8000:8000 \
  -v hf-hub-cache:/home/ubuntu/.cache/huggingface/hub \
  ghcr.io/speaches-ai/speaches:latest-cuda
```

Then set `WHISPER_URL=http://YOUR_GPU_MACHINE:8000` in `.env` and run
`docker compose up -d`.

- `whisper_model` still picks the size, so try `large`: it gives the best
  captions. The server downloads a model the first time it's used.
- The GPU has to fit Whisper next to your LLM. Both unload when they're idle
  for a few minutes, but if Whisper runs out of memory, pick a smaller size.
- If the server is off, jobs fail and say so; they never switch to the CPU.
- Other servers with the OpenAI-style API work if they return word timestamps.
  Set `WHISPER_SERVER_MODEL` to their model name.
- `/settings show` and the Settings page show which one is in use.

---

## Sharing the PC with Idle Hands

If the PC with Ollama runs Idle Hands, Vod2Shorts can take turns with
everything else on it. Jobs then use its GPU only when Idle Hands says so. On a
pause, the request that's running is dropped at once and sent again afterwards;
nothing that was already finished is lost. Nothing else has to run on the PC.

1. In Idle Hands, turn on **Other computers** and copy the key.
2. In `.env`, set the PC's address and that key, then run `docker compose up -d`:

   ```
   IDLE_HANDS_ADDRESS=192.168.1.50
   IDLE_HANDS_KEY=the-key
   ```
3. Turn on **Share the PC with Idle Hands** on the Settings page, or
   `idle_hands` with `/settings set`. New jobs use it.

**Or let Idle Hands queue the LLM calls.** Copy the Ollama address from **Other
computers** into `OLLAMA_HOST` in `.env`, in place of `http://...:11434`, and
set `IDLE_HANDS_ADDRESS` to the same PC. Each LLM call then waits its turn there
by itself, even with `idle_hands` off, and is sent again if a pause cuts it off.
Transcribing on the PC still takes a turn, which the job gives back before the
LLM starts. `/settings show` and the Settings page say when this is in use.

With a Whisper server in Docker on that PC, also set
`IDLE_HANDS_CONTAINER=speaches` and tick that container in Idle Hands. It then
runs only during a turn, so create it without `--restart unless-stopped`.

- The PC is only held while transcribing (on the PC or a Whisper server) and while the
  LLM scores and picks clips. Downloading and making the Shorts happen on the
  server, so other jobs get the GPU meanwhile.
- A job that's waiting says "Waiting for the PC" instead of its step, with the
  reason if Idle Hands doesn't answer or refuses. Cancelling works while it waits.
- The key is sent unencrypted, so use this on your own network only.

---

## Accessing from another machine

The web server binds to `0.0.0.0:6800` by default, so it's reachable from any device on the same network:

```
http://<server-ip>:6800
```

To find your server's IP:

```bash
# Linux
ip addr show | grep "inet " | grep -v 127.0.0.1

# macOS
ipconfig getifaddr en0
```

The web server has **no login**. Only expose it on a network you trust, or bind it to this machine only with `python3 web_server.py --host 127.0.0.1`.

If you're behind a firewall, open port 6800:

```bash
# Ubuntu (ufw)
sudo ufw allow 6800/tcp
```

---

## Troubleshooting

**FFmpeg not found**

```
AudioExtractionError: FFmpeg is not installed or not accessible on PATH
```

Install FFmpeg:
- macOS: `brew install ffmpeg`
- Ubuntu: `sudo apt install ffmpeg`
- Docker: already included in the image

---

**Whisper model download fails (SSL error on macOS)**

The pipeline points Python at `certifi`'s certificate bundle when `certifi` is installed (it never disables TLS verification). If you still see SSL errors:

```bash
pip3 install certifi
/Applications/Python\ 3.x/Install\ Certificates.command
```

---

**No clips generated**

- The video may have no speech — try a video with clear dialogue
- Lower `--top-n` if the video is short
- Check that FFmpeg can read the video format: `ffprobe input.mp4`

---

**Ollama connection refused**

```
LLMScoringError: LLM endpoint unreachable at 'http://localhost:11434/api/generate'
```

- Check `OLLAMA_HOST` points at your Ollama server, and that the server
  accepts connections from this machine (`curl $OLLAMA_HOST/api/tags`)
- Make sure the model is pulled on that server: `ollama pull llama3.2:1b`
- LLM scoring is optional — omit `--llm` (or turn `llm_enabled` off) to skip it

---

**LLM returns empty responses**

```
LLM returned no parseable SCORE for window at 123.4s; defaulting to 0.0. Response: ''
```

- The model may not be loaded on the Ollama server: `ollama pull llama3.2:1b`
- Try a smaller model if the current one is too slow: `--llm-model llama3.2:1b`
- Check the Ollama server's own logs
- LLM scoring will fall back to text+audio scoring only

---

**Docker: port 6800 already in use**

Change the host port in `docker-compose.yml`:

```yaml
ports:
  - "7000:6800"   # maps host port 7000 to container port 6800
```

Then access the UI at `http://localhost:7000`.

---

## Development

```bash
pip3 install -r requirements-dev.txt
python3 -m pytest
```

Semantic-dedup tests are skipped automatically when `sentence-transformers` or its model is unavailable.

Planned work and known issues are tracked in [docs/ROADMAP.md](docs/ROADMAP.md); release notes are in [docs/CHANGELOG.md](docs/CHANGELOG.md).
