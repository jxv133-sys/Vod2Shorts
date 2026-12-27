# Web GUI rebuild, mass clip and Ready folders

Status: waiting for approval

## Why

One person clips many VODs for one channel. They want to paste a list of
links, walk away, review what comes back, and end up with folders that hold
a finished Short plus the text to paste into YouTube. The current web page
grew around one upload at a time: one 3,000-line file, with review and
settings mixed together.

## Goals

1. **Mass clip:** paste many links in the web GUI or Discord.
2. **Proposed text:** every clip has a suggested title, description and
   hashtags that can be changed in the GUI or Discord.
3. **Ready folders:** kept clips download from the web GUI as folders with
   `short.mp4` and `upload.txt`.
4. **A clean GUI** built around New batch → Review → Ready.

## Not in this part

- Uploading to YouTube (dropped by the user).
- Part 2, better clip picking: 15–45 s clips that open on a strong line, an
  LLM check on the opening and on standing alone, 3–5 specific hashtags.
- Part 3, GPU transcription through a Whisper server at `WHISPER_URL`.
- Logins for the web GUI. It stays a private-network tool, as today.

Parts 2 and 3 each get their own short design.

## What would make this a failure

- One bad link stops the batch.
- An edited title is lost on restart or overwritten by a suggestion.
- Something the old page could do has silently disappeared.

## Mass clip

- **GUI:** a text box, one link per line, up to 25. Blank lines and repeated
  links are dropped. Shared options: clips per VOD, quality, LLM on/off;
  defaults come from the saved settings.
- **Discord:** `/clip link:` accepts several links separated by spaces, up to
  10. Each VOD gets its own status message and thread, as now.
- Each link is one ordinary job. The existing job limit already runs them in
  order. Jobs from one GUI submit share a `batch_id`, used to group them.
- Links that aren't http(s) are reported straight away and the rest start.
  A link that fails later marks only its own job failed, with a Retry button.
- "Cancel batch" cancels every queued or running job in the batch.
- **All link jobs use the 10-day VOD cache.** Today, web link jobs skip it.
  A VOD in the cache is never deleted by a job finishing.
- An already-downloaded VOD can be picked in the GUI, like `/clip cached:`.
- Clips from GUI batches are reviewed in the GUI; they aren't posted to
  Discord. Discord jobs show up in both places.

## Title, description and hashtags

- New clip fields: `description` and `hashtags` (a list), next to `title`.
  They are filled once, when the job finishes, from the LLM's answer.
- Without an LLM answer: title = VOD title, description empty, hashtags =
  `#shorts`. Clips made before this change get the same defaults.
- Limits: title 100 characters, description 4,000, at most 15 hashtags.
  Hashtags are cleaned: `#` added, spaces and punctuation removed,
  duplicates dropped regardless of case.
- **Discord:**
  - The clip message shows all three.
  - `/edit clip:` opens a pop-up form filled with the current values.
  - `/tags add clip: tags:` and `/tags remove clip: tags:` are the quick way.
  - `clip:` suggests clips by title; inside a VOD's thread, only that VOD's.
- **GUI:** the fields are edited in place and saved when you leave them.
- An edit from either side updates the Discord message. The bot checks for
  GUI edits about every 30 seconds.

## Ready folders

A kept clip is ready once its vertical version is done.

```
Insane 1v4 clutch/
  short.mp4
  upload.txt
```

`upload.txt` is laid out for copy and paste:

```
TITLE
Insane 1v4 clutch

DESCRIPTION
He was one second from losing the round.

#shorts #valorant #clutch
```

- Download one folder, a selection, or all, as a zip built at that moment,
  so it always has the latest text. No second copy sits on disk.
- Folder names are cleaned for Windows; duplicates get " (2)".
- If the vertical version failed, the clip shows the error and a Retry
  button. If `vertical_on_keep` is off, the folder holds the original clip.
- "Mark uploaded" moves a clip to an Uploaded list, so "Download all" gives
  only new ones. Kept clips are still never deleted automatically.

## The page

Four views, each with its own address (`#new`, `#review`, `#ready`,
`#settings`), dark theme, usable on a phone.

- **New batch:** the link box, cached VODs, file upload, and the running
  batches with one progress line per VOD. A VOD opens to its stages and log.
- **Review:** one clip at a time: video, editable text, "why this clip",
  Keep and Discard. Keys: K keep, D discard, arrows to move, Space to play.
  Filter by VOD and by state. Discard can be undone for an hour, as now.
- **Ready:** a grid with checkboxes, download, Mark uploaded.
- **Settings:** the saved settings the bot also changes, the Ollama address,
  and the old Advanced sliders, folded away.

Carried over from the old page: file upload, every option, live log, cancel,
re-run, delete clip, download original clips, the facecam editor.

## Approaches

- **A. Plain HTML, CSS and JS split into files (picked).** No build step, so
  Docker doesn't change. State has to be handled by hand.
- **B. React.** Better for a large app; adds a build step and upkeep for a
  one-person tool.

## Building it

- `web/index.html` becomes a shell, with `web/css/` and `web/js/` modules
  (api, router, one file per view, facecam editor). Flask serves only those
  folders. All text from VODs or the LLM is inserted as text, never as HTML.
- New server code goes in its own files, not into `web_server.py`:
  `web_api.py` for the GUI routes, `clip_text.py` for cleaning and defaults,
  `ready_export.py` for folder names, `upload.txt` and zips. The bot API and
  the GUI call the same functions, so both follow the same rules.
- Zips are written to a temporary file, not held in memory.

## Testing

- Unit tests for text cleaning, link parsing, folder names and `upload.txt`.
- API tests for batches (one bad link among good ones), edits, review, zips.
- Bot tests for several links, `/edit` and `/tags`.
- A browser run through New batch → Review → Ready with a short made-up
  video, on desktop and phone sizes, with screenshots.
