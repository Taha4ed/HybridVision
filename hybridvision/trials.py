"""Aggregate trial metrics without identifying information."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


STATES = {
    "likely_live": "likely_live",
    "suspect": "suspect",
    "uncertain": "uncertain",
    "loading": "loading",
    "unavailable": "unavailable",
}


def scenario_label(value):
    labels = {"Live": "Live", "Print": "Print", "Screen replay": "Screen"}
    return labels.get(value, "Unlabeled")


class Trial:
    def __init__(self, scenario, source):
        self.scenario = scenario_label(scenario)
        self.source = source if source in ("Camera", "Video") else "Other"
        self.frames = 0
        self.duration = 0.0
        self.counts = dict.fromkeys(STATES, 0)
        self.matched = 0
        self.boundary = 0
        self.challenge = 0
        self.completed = False
        self.first_match = None
        self.first_result = None

    def observe(self, seconds, matched, state, boundary, challenge, completed):
        if math.isfinite(seconds):
            self.duration = max(self.duration, float(seconds))
        self.frames += 1
        if matched:
            self.matched += 1
            if self.first_match is None:
                self.first_match = self.duration
        if state not in STATES or not matched:
            state = "unavailable"
        self.counts[state] += 1
        if self.first_result is None and state in ("likely_live", "suspect", "uncertain"):
            self.first_result = self.duration
        self.boundary += int(bool(boundary))
        self.challenge += int(bool(challenge))
        self.completed = self.completed or bool(completed)

    def summary(self):
        if not self.frames:
            return "No frames processed."
        matched = f"{self.matched}/{self.frames} frames matched"
        if not self.matched:
            return f"{self.duration:.1f} s · {matched}"
        return (
            f"{matched} · First match {self.first_match:.1f} s\n"
            f"Likely live {self.counts['likely_live']} · Suspect {self.counts['suspect']} frames"
        )

    def export(self, path):
        data = {
            "schema": 7,
            "scenario": self.scenario,
            "source": self.source,
            "duration_s": round(self.duration, 3),
            "first_match_s": None if self.first_match is None else round(self.first_match, 3),
            "first_result_s": None if self.first_result is None else round(self.first_result, 3),
            "total_frames": self.frames,
            "matched_frames": self.matched,
            "passive_frames": {STATES[key]: count for key, count in self.counts.items()},
            "border_frames": self.boundary,
            "challenge_requested": self.challenge > 0 or self.completed,
            "challenge_completed": self.completed,
        }
        target = Path(path)
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            temp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp_path, target)
        finally:
            temp_path.unlink(missing_ok=True)
