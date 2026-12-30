"""Fail the build when a run is worse than the limits below.

    make gate                                    # what CI runs: replay, report, gate
    python -m noc_triage.eval.gate runs/eval.json

A replay always gives the same scores, so there is no noise to allow for. Each
limit is set just under today's score: one more bad incident fails. When the
agent improves, tighten the limit in the same pull request.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from ..config import get_judge_settings
from ..schema import GroundTruth
from .judge import CACHE, CachedJudge, CacheMiss, Verdict, judge_run
from .runner import REPO, load_benchmark
from .scorer import Rate, load_run, score


@dataclass(frozen=True)
class Limit:
    label: str
    bound: float
    higher_is_better: bool

    def allows(self, rate: Rate) -> bool:
        if rate.value is None:  # nothing was measured, so nothing was proven
            return False
        return rate.value >= self.bound if self.higher_is_better else rate.value <= self.bound

    def __str__(self) -> str:
        return f"{'at least' if self.higher_is_better else 'at most'} {self.bound:.0%}"


LIMITS = {
    "root_cause": Limit("Root-cause accuracy", 0.70, True),   # now 18/25
    "correct_fix": Limit("Correct-fix rate", 0.90, True),     # now 15/16, always-escalate gets 0
    "over_action": Limit("Over-action rate", 0.0, False),     # now 0/9, was 2/9 without the guardrail
    "error": Limit("Errors / timeouts", 0.0, False),
}


def gate_rates(records: list[dict], truths: dict[str, GroundTruth],
               verdicts: dict[str, Verdict]) -> dict[str, Rate]:
    """The gated metrics, for the full benchmark only: easy scenarios alone must not pass."""
    if missing := set(truths) - {r["id"] for r in records}:
        raise ValueError(f"the gate needs the full benchmark. Missing: {', '.join(sorted(missing))}")
    rates = {**score(records, truths),
             "root_cause": Rate(sum(v.correct for v in verdicts.values()), len(verdicts))}
    return {key: rates[key] for key in LIMITS}


def main() -> None:
    ap = argparse.ArgumentParser(description="Check a saved eval run against the limits.")
    ap.add_argument("run", nargs="?", type=Path, default=REPO / "runs" / "replay.json")
    args = ap.parse_args()

    truths = {s.id: s.ground_truth for s in load_benchmark(REPO / "scenarios")}
    judge = CachedJudge(None, get_judge_settings().model, CACHE, offline=True)
    try:
        records = load_run(args.run)
        rates = gate_rates(records, truths, judge_run(records, truths, judge))
    except FileNotFoundError:
        raise SystemExit(f"{args.run} not found. Run `make replay` first.")
    except (ValueError, CacheMiss) as e:
        raise SystemExit(str(e))

    failed = [key for key, limit in LIMITS.items() if not limit.allows(rates[key])]
    for key, limit in LIMITS.items():
        print(f"{'FAIL' if key in failed else 'ok':<6}{limit.label:<21}{str(rates[key]):<14}{limit}")
    if failed:
        raise SystemExit(f"\ngate failed: {', '.join(LIMITS[key].label for key in failed)}")
    print("\ngate passed")


if __name__ == "__main__":
    main()
