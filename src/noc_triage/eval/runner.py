"""One-shot eval job: run the agent over the benchmark and save what it did.

    python -m noc_triage.eval.runner                  # all scenarios
    python -m noc_triage.eval.runner --only inc-100   # one or more, for a quick check

Writes two files: the outcome of each incident (eval.json) and the steps that
led to it (eval.traces.jsonl, one line per model request).

The runner only records. Scoring reads the saved file, so metrics can change
without calling the model again.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from ..agent.loop import Scratchpad, run_incident
from ..agent.runbook import RunbookIndex
from ..config import get_settings, make_client
from ..schema import Scenario, load_scenario

REPO = Path(__file__).resolve().parents[3]


def load_benchmark(scen_dir: Path, only: list[str] | None = None) -> list[Scenario]:
    """Load scenarios in id order. Unknown ids are an error, not a silent skip."""
    scenarios = sorted((load_scenario(str(p)) for p in scen_dir.glob("*.yaml")), key=lambda s: s.id)
    if only:
        unknown = set(only) - {s.id for s in scenarios}
        if unknown:
            raise ValueError(f"unknown scenario id(s): {', '.join(sorted(unknown))}")
        scenarios = [s for s in scenarios if s.id in only]
    if not scenarios:
        raise ValueError(f"no scenarios found in {scen_dir}")
    return scenarios


def to_record(scenario: Scenario, pad: Scratchpad, seconds: float) -> dict:
    """Flatten one run. No ground truth here: the scorer joins it by id."""
    return {
        "id": scenario.id,
        # The loop falls back to escalation when a run fails. Only a real
        # proposal counts as ok, so a failure can't be scored as a good answer.
        "status": "ok" if pad.stop_reason == "proposed" else "error",
        "stop_reason": pad.stop_reason,
        "error": pad.error,
        "proposal": pad.proposal,
        "tools_used": [s.tool for s in pad.trace if s.status == "ok"],
        "steps_used": pad.steps_used,
        "attempts": pad.attempts,
        "malformed": pad.malformed,
        "seconds": round(seconds, 2),
    }


def trace_lines(scenario: Scenario, pad: Scratchpad) -> str:
    """One JSON line per model request, with its tool calls nested inside."""
    return "".join(json.dumps({"id": scenario.id, **asdict(turn)}) + "\n" for turn in pad.turns)


def trace_path(out: Path) -> Path:
    """runs/eval.json -> runs/eval.traces.jsonl, so a run's two files stay paired."""
    return out.with_suffix(".traces.jsonl")


def run_benchmark(client, scenarios: list[Scenario], root: Path, out: Path, *,
                  model: str, seed: int, served_model: str = "") -> list[dict]:
    """Run every scenario and save after each, so a crash keeps earlier results."""
    out.parent.mkdir(parents=True, exist_ok=True)
    traces = trace_path(out)
    traces.write_text("", encoding="utf-8")  # drop the previous run's traces
    index = RunbookIndex()  # built once, shared by all incidents
    records: list[dict] = []
    for n, scn in enumerate(scenarios, 1):
        start = time.perf_counter()
        pad = run_incident(client, scn, root, index, model=model, seed=seed)
        rec = to_record(scn, pad, time.perf_counter() - start)
        records.append(rec)
        with traces.open("a", encoding="utf-8") as f:
            f.write(trace_lines(scn, pad))
        out.write_text(json.dumps({
            "config": {"model": served_model or model, "seed": seed, "planned": len(scenarios)},
            "incidents": records,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"[{n:>2}/{len(scenarios)}] {scn.id}  {rec['status']:<5}  "
              f"{rec['proposal']['action']:<27} {rec['seconds']:6.1f}s", flush=True)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the triage agent over the benchmark.")
    ap.add_argument("--only", nargs="+", metavar="ID", help="run just these scenario ids")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "eval.json")
    args = ap.parse_args()

    try:
        scenarios = load_benchmark(REPO / "scenarios", args.only)
    except ValueError as e:
        raise SystemExit(str(e))

    settings, client = get_settings(), make_client()
    try:  # fail now rather than record one connection error per scenario
        served = Path(client.models.list().data[0].id).name
    except Exception as e:
        raise SystemExit(f"model server not usable at {settings.base_url} ({type(e).__name__}). "
                         "Run `make model` in another terminal.")

    records = run_benchmark(client, scenarios, REPO, args.out,
                            model=settings.model, seed=args.seed, served_model=served)
    errors = sum(r["status"] == "error" for r in records)
    print(f"\n{len(records)} incidents, {errors} error(s) -> {args.out}, {trace_path(args.out).name}")


if __name__ == "__main__":
    main()
