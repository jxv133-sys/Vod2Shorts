"""What happened while a job ran, for the web page: steps, moments, problems.

Filled in by the pipeline as it goes and saved with the job. The page asks for
it every few seconds from another thread, so dicts are never given new keys
after they're added.
"""

from __future__ import annotations

import time
from statistics import median

SCORE, PICK = 3, 4          # stages, as in Job.add_progress
PER_VIDEO = (0, 1, 2, 3)    # stages that take longer for a longer video; the rest, for more clips
PAST_JOBS = 10              # how many earlier jobs the time left is based on

# What became of a moment
CHECKING, KEPT, WEAK, OVERLAP, REPEAT, EXTRA = "checking", "kept", "weak", "overlap", "repeat", "extra"
DROPPED = (WEAK, OVERLAP, REPEAT, EXTRA)


class JobReport:
    def __init__(self, data: dict | None = None) -> None:
        data = data or {}
        self.steps: list[dict] = data.get("steps") or []      # {"stage", "start", "end"}
        self.moments: list[dict] = data.get("moments") or []
        self.notes: list[str] = data.get("notes") or []
        self.length: float = data.get("length") or 0.0        # of the video, in seconds
        self.doing: tuple[str, int, int] = ("", 0, 0)         # (what, done, total) in this step

    def to_dict(self) -> dict:
        return {"steps": self.steps, "moments": self.moments, "notes": self.notes, "length": self.length}

    # -- filled in while the job runs ----------------------------------------

    def step(self, stage: int) -> bool:
        """Note that *stage* is running. True if it has only just begun."""
        if self.steps and self.steps[-1]["stage"] == stage and not self.steps[-1]["end"]:
            return False
        self.finish()
        self.steps.append({"stage": stage, "start": time.time(), "end": 0.0})
        self.doing = ("", 0, 0)
        return True

    def finish(self) -> None:
        if self.steps and not self.steps[-1]["end"]:
            self.steps[-1]["end"] = time.time()

    def progress(self, what: str, done: int, total: int) -> None:
        self.doing = (what, done, total)

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def add_moment(self, start: float, end: float) -> dict:
        moment = {"start": start, "end": end, "hook": None, "standalone": None, "payoff": None,
                  "ending": None, "reason": "", "result": CHECKING}
        self.moments.append(moment)
        return moment

    # -- read by the page ------------------------------------------------------

    def counts(self) -> dict:
        results = [m["result"] for m in self.moments]
        dropped = sum(r in DROPPED for r in results)
        kept = results.count(KEPT)
        return {"total": len(results), "checked": kept + dropped, "kept": kept, "dropped": dropped}

    def seconds(self) -> list[dict]:
        """How long each step took, or has taken so far."""
        now = time.time()
        return [{"stage": s["stage"], "seconds": round((s["end"] or now) - s["start"], 1)}
                for s in self.steps]

    def elapsed(self) -> float:
        return round(sum(s["seconds"] for s in self.seconds()), 1)

    def time_left(self, clips: int, past: list[tuple["JobReport", int]], fraction: float) -> float | None:
        """Seconds to go, or None if there's nothing to base it on.

        *past* holds the reports of finished jobs like this one with the clips
        asked of each; *fraction* is how much of the current step is done.
        """
        if not self.length or not self.steps:
            return None
        rates: dict[int, list[float]] = {}
        for report, asked in past:
            if not report.length or not asked:
                continue
            for step in report.seconds():
                size = report.length if step["stage"] in PER_VIDEO else asked
                rates.setdefault(step["stage"], []).append(step["seconds"] / size)
        stage = self.steps[-1]["stage"]

        def usual(of: int) -> float | None:
            size = self.length if of in PER_VIDEO else clips
            return median(rates[of]) * size if of in rates else None

        later = [usual(s) for s in range(stage + 1, 8)]
        if None in later:
            return None
        spent = self.seconds()[-1]["seconds"]
        expected = usual(stage)
        if expected is not None and expected > spent:
            now = expected - spent
        elif fraction > 0.05:
            now = spent * (1 - fraction) / fraction
        elif expected is None:
            return None
        else:
            now = 0.0   # slower than usual, and no telling how much
        return round(now + sum(later))


def time_left(job, jobs) -> float | None:
    """Seconds until *job* is done, going by earlier ones that ran the same way."""
    def asked(j) -> int:
        return int(j.job_config_options.get("top_n") or 0)

    llm = job.job_config_options.get("llm_enabled")
    past = [(j.report, asked(j)) for j in jobs if j.status == "done" and j.report.steps
            and j.job_config_options.get("llm_enabled") == llm][-PAST_JOBS:]
    return job.report.time_left(asked(job), past, job.step_fraction())
