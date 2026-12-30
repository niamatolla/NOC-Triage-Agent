"""Telemetry backend for the agent's tools.

query_metrics and search_logs read one incident's fixtures using this. The
parse functions read their output back into values for the guardrail.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


@dataclass
class TelemetrySource:
    metrics_path: Path
    logs_path: Path
    device: str = "device"

    @classmethod
    def from_scenario(cls, scenario, root) -> "TelemetrySource":
        root = Path(root)
        alarm = scenario.seed_alarm
        # Alarms look like "<problem> on <device>", so take the text after the last " on "
        device = alarm.split(" on ")[-1].strip() if " on " in alarm else "device"
        return cls(root / scenario.telemetry.metrics, root / scenario.telemetry.logs, device)

    def _rows(self):
        with open(self.metrics_path, newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _window_n(window: str, total: int) -> int:
        """Translate a window like '15m' into a row count (fixtures are 1 row/min)."""
        if not window:
            return total
        w = window.strip().lower()
        if w in ("all", "full", "max"):
            return total
        # Keep only the number, so "15m" becomes 15
        digits = "".join(ch for ch in w if ch.isdigit())
        n = int(digits) if digits else total
        return max(1, min(n, total))

    def query_metrics(self, service: str = "", window: str = "15m") -> str:
        rows = self._rows()
        if not rows:
            return "no metrics available"
        n = self._window_n(window, len(rows))
        recent = rows[-n:]
        cols = [c for c in rows[0].keys() if c != "timestamp"]
        out = [f"device={self.device} window={window} rows={n} (of {len(rows)})"]
        movers = []
        for c in cols:
            vals = [v for v in (_to_float(r[c]) for r in recent) if v is not None]
            if not vals:
                continue
            # Compare the average of the first third with the last third to spot a trend
            third = max(1, len(vals) // 3)
            base, tip = mean(vals[:third]), mean(vals[-third:])
            hi, lo = max(vals), min(vals)
            spread = hi - lo
            # Moving means the average shifted by at least half of the full range
            moved = spread > 1e-6 and abs(tip - base) >= 0.5 * spread
            tag = f"  <-- MOVING {'up' if tip > base else 'down'}" if moved else ""
            out.append(f"  {c}: first={vals[0]:g} last={vals[-1]:g} max={hi:g} min={lo:g}{tag}")
            if moved:
                movers.append(c)
        out.append("movers: " + (", ".join(movers) if movers else "none obvious"))
        return "\n".join(out)

    def search_logs(self, query: str = "", service: str = "", limit: int = 20) -> str:
        lines = self.logs_path.read_text().splitlines()
        if query:
            tokens = [t for t in query.lower().replace(",", " ").split() if t]
            # Keep a line if it contains any of the search words
            hits = [ln for ln in lines if any(t in ln.lower() for t in tokens)]
        else:
            hits = lines[-limit:]
        if not hits:
            # No match: show the latest lines so the agent still has something to read
            tail = "\n".join(lines[-limit:])
            return f"no log lines match {query!r}; last {min(limit, len(lines))} lines:\n{tail}"
        return f"{len(hits)} line(s) match {query!r} (up to {limit}):\n" + "\n".join(hits[:limit])


@dataclass(frozen=True)
class Reading:
    """One metric as query_metrics reported it."""
    last: float
    trend: str = ""  # up | down | "" when it is not moving


_METRIC_LINE = re.compile(r"  (\w+): first=\S+ last=(\S+) max=\S+ min=\S+(?:  <-- MOVING (up|down))?")


def parse_metrics(text: str) -> dict[str, Reading]:
    """Read query_metrics output back into values.

    The first line repeats the window the model asked for, so that text is the
    model's. A forged metric in it is overwritten by the real one further down.
    """
    return {m[1]: Reading(float(m[2]), m[3] or "")
            for m in map(_METRIC_LINE.fullmatch, text.splitlines()) if m}


def parse_log_lines(text: str) -> list[str]:
    """Read search_logs output back into log lines.

    The first line repeats the model's query, so it is dropped: searching for
    an error must not count as finding it.
    """
    return text.splitlines()[1:]
