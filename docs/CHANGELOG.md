# Changelog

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
