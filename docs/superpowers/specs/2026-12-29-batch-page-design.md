# New batch page: see how a VOD went without the log

**Why:** the page showed a stage and a percentage; everything else (why only 3
clips, what was dropped, waiting for the PC) was only in the log, which was lost
on a restart. Starting a batch also took up most of the page.

**What:**
- One slim bar to paste links. Settings, downloaded VODs and files are behind
  "Options".
- A card per VOD: picture, length, steps, what it's doing in numbers, time so
  far and roughly left, whether it waits for the PC, problems in plain words.
- When done: the clips as small pictures that open in Review, every dropped
  moment with its ratings and the reason, the time per step, and the log.
- All of it is saved. VODs from before this don't have it.

**Not changed:** Review, Ready, Settings, the colours, the bot.

**Approaches:** reading the numbers back out of the log lines (no server change,
but breaks whenever a line is reworded) or keeping a small record per job that
the pipeline fills in. The record was chosen.

**How:** `job_report.JobReport` holds steps, moments and notes, and is saved with
the job. `pick_clips(report=…)` fills in the moments. Time left is the median of
earlier VODs, scaled by the video's length or the number of clips. Logs and
pictures are files in the data folder and go when the job is removed.
