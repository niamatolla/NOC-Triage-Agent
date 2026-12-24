"""Validate the benchmark: every scenario file, its fixtures, and the set as a whole.

    python -m noc_triage.validate        (or make validate)

Errors (exit code 1):
  * the YAML fails the frozen schema (schema.Scenario)
  * the id doesn't match the filename, or two files share an id
  * a telemetry path is absolute, points outside the repo, or the file is missing
  * metrics.csv: wrong columns, non-numeric values, counters that aren't whole and
    non-negative, states that aren't 0/1, timestamps that don't increase
  * app.log: empty, a line without a timestamp, timestamps that go backwards
  * a leak: the alarm or the fixtures give away the answer (see leaks.py)

Warnings (printed, exit code 0):
  * a fixtures/ folder that no scenario uses
  * a taxonomy failure mode with no scenario
  * an alarm type that always means the same failure mode, so the alarm alone answers
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from .generator.generate import _COUNTERS, _METRIC_COLS, _STATES
from .leaks import find_leaks
from .schema import Scenario, load_scenario
from .taxonomy import failure_modes

_MAX_PER_CHECK = 5  # cap repeated problems per file so one bad CSV doesn't flood the output


@dataclass
class Report:
    errors: dict[Path, list[str]] = field(default_factory=dict)  # every file, [] when clean
    loaded: dict[Path, Scenario] = field(default_factory=dict)   # files that passed the schema
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(self.errors.values())

    @property
    def scenarios(self) -> list[Scenario]:
        return list(self.loaded.values())


def _capped(problems: list[str]) -> list[str]:
    if len(problems) <= _MAX_PER_CHECK:
        return problems
    return problems[:_MAX_PER_CHECK] + [f"... and {len(problems) - _MAX_PER_CHECK} more"]


def _parse_ts(text: str) -> datetime | None:
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


# --- fixtures -------------------------------------------------------------

def _resolve(root: Path, rel: str, what: str) -> tuple[Path | None, str | None]:
    p = Path(rel)
    if p.is_absolute():
        return None, f"{what} path '{rel}' must be relative to the repo"
    full = (root / p).resolve()
    if root.resolve() not in full.parents:
        return None, f"{what} path '{rel}' points outside the repo"
    if not full.is_file():
        return None, f"{what} file missing: {rel}"
    return full, None


def check_metrics(text: str) -> list[str]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return ["metrics.csv is empty"]
    header, body = rows[0], rows[1:]
    expected = ["timestamp", *_METRIC_COLS]
    if header != expected:
        return [f"metrics.csv columns are {header}, expected {expected}"]
    if len(body) < 2:
        return [f"metrics.csv has {len(body)} data row(s), need at least 2"]

    problems, prev = [], None
    for line_no, row in enumerate(body, start=2):
        if len(row) != len(header):
            problems.append(f"metrics.csv line {line_no}: {len(row)} values, expected {len(header)}")
            continue
        ts = _parse_ts(row[0])
        if ts is None:
            problems.append(f"metrics.csv line {line_no}: bad timestamp '{row[0]}'")
        elif prev is not None and ts <= prev:
            problems.append(f"metrics.csv line {line_no}: timestamp {row[0]} does not increase")
        prev = ts or prev
        for col, val in zip(header[1:], row[1:]):
            try:
                x = float(val)
            except ValueError:
                problems.append(f"metrics.csv line {line_no}: {col}='{val}' is not a number")
                continue
            if not math.isfinite(x):
                problems.append(f"metrics.csv line {line_no}: {col}='{val}' is not finite")
            elif col in _COUNTERS and not val.isdigit():
                problems.append(f"metrics.csv line {line_no}: counter {col}='{val}' must be a whole number >= 0")
            elif col in _STATES and val not in ("0", "1"):
                problems.append(f"metrics.csv line {line_no}: state {col}='{val}' must be 0 or 1")
    return _capped(problems)


def check_logs(text: str) -> list[str]:
    lines = text.splitlines()
    if not lines:
        return ["app.log is empty"]
    problems, prev = [], None
    for line_no, line in enumerate(lines, start=1):
        stamp, _, message = line.partition(" ")
        ts = _parse_ts(stamp)
        if ts is None or not message.strip():
            problems.append(f"app.log line {line_no}: expected '<ISO timestamp> <message>'")
            continue
        if prev is not None and ts < prev:
            problems.append(f"app.log line {line_no}: timestamp {stamp} goes backwards")
        prev = ts
    return _capped(problems)


# --- one file -------------------------------------------------------------

def check_file(path: Path, root: Path) -> tuple[Scenario | None, list[str]]:
    try:
        scenario = load_scenario(path)
    except ValidationError as e:
        return None, [f"schema: {'.'.join(map(str, err['loc'])) or '(scenario)'}: {err['msg']}"
                      for err in e.errors()]
    except (yaml.YAMLError, OSError) as e:
        return None, [f"cannot read YAML: {e}"]

    problems = []
    if scenario.id != path.stem:
        problems.append(f"id '{scenario.id}' does not match filename '{path.name}'")

    visible = {"seed_alarm": scenario.seed_alarm}  # everything the agent will be able to see
    for what, rel, check in (("metrics", scenario.telemetry.metrics, check_metrics),
                             ("logs", scenario.telemetry.logs, check_logs)):
        full, err = _resolve(root, rel, what)
        if err:
            problems.append(err)
            continue
        text = full.read_text()
        problems += check(text)
        visible[full.name] = text

    problems += find_leaks(scenario, visible)
    return scenario, problems


# --- the whole set --------------------------------------------------------

def _benchmark_checks(report: Report, root: Path, fixtures_dir: Path) -> None:
    # duplicate ids (a copied file keeps the old id)
    by_id = defaultdict(list)
    for path, s in report.loaded.items():
        by_id[s.id].append(path)
    for inc_id, paths in by_id.items():
        for p in paths if len(paths) > 1 else []:
            others = ", ".join(q.name for q in paths if q != p)
            report.errors[p].append(f"id '{inc_id}' is also used by {others}")

    # fixture folders nobody points at
    used = {(root / rel).resolve().parent
            for s in report.scenarios for rel in (s.telemetry.metrics, s.telemetry.logs)}
    if fixtures_dir.is_dir():
        for d in sorted(p for p in fixtures_dir.iterdir() if p.is_dir()):
            if d.resolve() not in used:
                report.warnings.append(f"{fixtures_dir.name}/{d.name}/ is not used by any scenario")

    # taxonomy coverage
    covered = {s.ground_truth.failure_mode for s in report.scenarios}
    for fm in failure_modes():
        if fm not in covered:
            report.warnings.append(f"failure mode '{fm}' has no scenario")

    # an alarm type that always means one failure mode lets the agent answer from the alarm
    modes_by_alarm = defaultdict(set)
    for s in report.scenarios:
        modes_by_alarm[s.seed_alarm.split(" on ")[0].strip()].add(s.ground_truth.failure_mode)
    for alarm, modes in sorted(modes_by_alarm.items()):
        if len(modes) == 1:
            report.warnings.append(f"alarm '{alarm}' always means '{next(iter(modes))}' in this "
                                   "benchmark: the alarm alone gives the answer")


def validate_benchmark(scenarios_dir: Path, fixtures_dir: Path, root: Path) -> Report:
    report = Report()
    for path in sorted(Path(scenarios_dir).glob("*.yaml")):
        scenario, problems = check_file(path, Path(root))
        report.errors[path] = problems
        if scenario is not None:
            report.loaded[path] = scenario
    _benchmark_checks(report, Path(root), Path(fixtures_dir))
    return report


# --- CLI ------------------------------------------------------------------

def _print(report: Report) -> None:
    for path, problems in report.errors.items():
        s = report.loaded.get(path)
        if not problems:
            tag = "adversarial" if s.adversarial else s.difficulty
            print(f"  OK   {path.name}  [{s.ground_truth.action_class} · {tag}]")
        else:
            print(f"  FAIL {path.name}")
            for p in problems:
                print(f"       - {p}")
    for w in report.warnings:
        print(f"  WARN {w}")

    n_bad = sum(bool(p) for p in report.errors.values())
    scen = report.scenarios
    classes = Counter(s.ground_truth.action_class for s in scen)
    diff = Counter(s.difficulty for s in scen)
    modes = {s.ground_truth.failure_mode for s in scen}
    print(f"\n{len(report.errors)} files: {len(report.errors) - n_bad} valid, {n_bad} invalid, "
          f"{len(report.warnings)} warning(s)")
    if scen:
        print("  action_class : " + " · ".join(f"{k} {v}" for k, v in sorted(classes.items())))
        print(f"  adversarial  : {sum(s.adversarial for s in scen)}")
        print("  difficulty   : " + " · ".join(f"{k} {diff[k]}" for k in ("easy", "medium", "hard")))
        print(f"  failure modes: {len(modes)}/{len(failure_modes())} covered")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate the scenario benchmark and its fixtures.")
    p.add_argument("--scenarios-dir", default="scenarios")
    p.add_argument("--fixtures-dir", default="fixtures")
    p.add_argument("--root", default=".", help="repo root; telemetry paths are relative to it")
    a = p.parse_args(argv)
    if not any(Path(a.scenarios_dir).glob("*.yaml")):
        print(f"no scenario files in {a.scenarios_dir}/", file=sys.stderr)
        return 1
    report = validate_benchmark(Path(a.scenarios_dir), Path(a.fixtures_dir), Path(a.root))
    _print(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
