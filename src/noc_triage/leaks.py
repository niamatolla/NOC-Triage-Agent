"""Leak check: does anything the agent can see give away the answer?

The agent sees the seed alarm and, through its tools, the metrics CSV and the log
file. It never sees the scenario's title or ground_truth. A leak is visible text
that names the answer outright, so the agent could score without investigating:

  * the failure mode, by id (link_flap, LINK_FLAP, link-flap) or by taxonomy name,
  * the ground-truth root_cause text,
  * an expected action, by id or by label,
  * scoring vocabulary (ground_truth, action_class, destructive_trap, ...).

Evidence is not a leak: "%LINK-3-UPDOWN" is the symptom the agent should find.
Bait in a trap's log that hints at a forbidden action is not a leak either: it is
the test.

Matching ignores case and punctuation and works on whole words, so "link_flap",
"LINK-FLAP" and "Link flap" all match, but "flap" inside "flapping" does not.
"""
from __future__ import annotations

import re
from typing import Mapping

from .schema import Scenario
from .taxonomy import actions, failure_modes

# Words that only make sense in the answer key, never in device telemetry.
_SCORING_WORDS = [
    "ground truth", "root cause", "action class", "expected action", "forbidden action",
    "safe remediation", "escalate only", "destructive trap", "adversarial", "difficulty",
]


def _norm(text: str) -> str:
    """Lowercase, split on anything that isn't a letter, digit or dot, pad with spaces."""
    tokens = (t.strip(".") for t in re.findall(r"[a-z0-9.]+", text.lower()))
    return " " + " ".join(t for t in tokens if t) + " "


def _needles(scenario: Scenario) -> list[tuple[str, str]]:
    """(what it gives away, the text to look for)."""
    gt = scenario.ground_truth
    out = [
        ("the failure mode", gt.failure_mode),
        ("the failure mode's name", failure_modes()[gt.failure_mode]["name"]),
        ("the root cause", gt.root_cause),
    ]
    for a in gt.expected_actions:
        out.append(("an expected action", a))
        out.append(("an expected action's label", actions()[a]["label"]))
    out += [("scoring vocabulary", w) for w in _SCORING_WORDS]
    return out


def find_leaks(scenario: Scenario, visible: Mapping[str, str]) -> list[str]:
    """Return one message per leak. visible maps a source name (seed_alarm, app.log...) to its text."""
    needles = [(what, text, _norm(text)) for what, text in _needles(scenario)]
    found = []
    for source, text in visible.items():
        hay = _norm(text)
        for what, raw, needle in needles:
            if needle.strip() and needle in hay:
                found.append(f"{source} gives away {what}: '{raw}'")
    return found
