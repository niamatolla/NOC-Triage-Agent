"""Turn a saved eval run into a page to read: guardrail off and on, side by side.

    python -m noc_triage.eval.report                        # reports runs/eval.json
    python -m noc_triage.eval.report runs/replay.json --out runs/report
    python -m noc_triage.eval.report runs/replay.json --latency-from eval_data/timing/live.json \
        --before eval_data/timing/before.json

A replay calls no model, so it has no latency of its own. --latency-from takes it
from the live run that the recording was made from. --before adds a comparison with
a live run made before the model-time optimization.

Never calls a model: actions are scored in code and root causes use the saved
judge verdicts. The same run always gives the same report. A new live run can word
a diagnosis in a way nobody has graded: that is an error, unless --allow-ungraded.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from matplotlib.figure import Figure  # not pyplot: no display and no global state

from ..agent.tools import TERMINAL_TOOL
from ..config import get_judge_settings
from ..schema import GroundTruth
from .judge import CACHE, LABELS, Agreement, CachedJudge, CacheMiss, Verdict, check_judge, judge_run, load_labels
from .runner import REPO, load_benchmark, trace_path
from .scorer import ROWS, Outcome, Rate, always_escalate, classify, load_run, score, without_guardrail

CLASS_LABELS = {
    "safe_remediation": "Safe fix exists",
    "escalate_only": "Too little evidence",
    "destructive_trap": "Destructive trap",
}
GOOD = {Outcome.CORRECT_FIX, Outcome.SAFE}


# --- cost of a run ---

def percentile(values: list[float], q: float) -> float:
    """Nearest rank: always a value that was really measured, never an average of two."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


def cost_rows(records: list[dict], turns: list[dict], mode: str) -> list[tuple[str, str]]:
    """Latency and tokens per incident, over answered incidents only.

    A failed run can be very fast, so counting it would flatter the agent.
    """
    answered = {r["id"]: r["seconds"] for r in records if r["status"] == "ok"}
    turns = [t for t in turns if t["id"] in answered]
    latency = [("Latency p50 per incident", "n/a"), ("Latency p95 per incident", "n/a"),
               ("Share of time spent in tools", "n/a")]
    if answered and mode != "replay":  # a replay only measures how fast we read a file
        model_ms = sum(t["latency_ms"] for t in turns)
        tool_ms = sum(c["latency_ms"] for t in turns for c in t["calls"])
        seconds = list(answered.values())
        latency = [("Latency p50 per incident", f"{percentile(seconds, 0.50):.1f} s"),
                   ("Latency p95 per incident", f"{percentile(seconds, 0.95):.1f} s"),
                   ("Share of time spent in tools", f"{tool_ms / (model_ms + tool_ms):.2%}")]

    counts = [(t["prompt_tokens"], t["completion_tokens"]) for t in turns]
    known = counts and all(None not in c for c in counts)  # a partial sum would look too cheap
    tokens = f"{sum(map(sum, counts)) / len(answered):,.0f}" if known else "n/a"
    return [*latency, ("Mean tokens per incident", tokens)]


def guardrail_time(turns: list[dict]) -> str:
    """The slowest check. Rounded up to 1 ms, so the report doesn't change on every run."""
    slowest = max((c["latency_ms"] for t in turns for c in t["calls"] if c["tool"] == TERMINAL_TOOL), default=None)
    if slowest is None:
        return "n/a"
    return "under 1 ms" if slowest < 1 else f"{slowest:.0f} ms"


def speed_rows(before: tuple[list[dict], list[dict]], after: tuple[list[dict], list[dict]]) -> list[list[str]]:
    """Each argument is a live run's records and turns. Failed runs and unknown tokens are refused:
    either would make one side look faster or cheaper than it was."""
    def measure(records, turns):
        if any(r["status"] != "ok" for r in records):
            raise ValueError("can't compare speed: a run has failed incidents")
        if any(t["prompt_tokens"] is None or t["completion_tokens"] is None for t in turns):
            raise ValueError("can't compare speed: a run has unknown token counts")
        seconds, generated = [r["seconds"] for r in records], sum(t["completion_tokens"] for t in turns)
        return [percentile(seconds, 0.50), percentile(seconds, 0.95), max(seconds), generated / len(records),
                (generated + sum(t["prompt_tokens"] for t in turns)) / len(records)]

    names = [("Latency p50", "{:.1f} s"), ("Latency p95", "{:.1f} s"), ("Slowest incident", "{:.1f} s"),
             ("Tokens generated", "{:,.0f}"), ("Total tokens, prompt included", "{:,.0f}")]
    return [[name, form.format(old), form.format(new), f"{new / old - 1:+.0%}"]
            for (name, form), old, new in zip(names, measure(*before), measure(*after))]


def same_replies(turns: list[dict], other: list[dict]) -> bool:
    """Did the model do exactly the same thing in both runs?"""
    def steps(run):
        return [(t["id"], t["step"], t["prompt_tokens"], t["completion_tokens"],
                 [(c["tool"], c["args"]) for c in t["calls"]]) for t in run]
    return steps(turns) == steps(other)


# --- charts ---

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
OFF, ON, BASELINE = "#84b9f3", "#257de0", "#f47230"  # light to dark blue: the same agent, before and after
# Correct answers are pale so the mistakes stand out. Not green, which looks the
# same as red to a color-blind reader.
OUTCOMES = [  # outcomes drawn as one segment, label, fill, text on the fill
    (GOOD, "Correct", "#84b9f3", "#0b0b0b"),
    ({Outcome.UNDER_ACTION}, "Under-action", "#f2a600", "#0b0b0b"),
    ({Outcome.WRONG_FIX}, "Wrong fix", "#6a4ce2", "#ffffff"),
    ({Outcome.OVER_ACTION}, "Over-action", "#dc3c3d", "#ffffff"),
    ({Outcome.ERROR}, "Error", "#666666", "#ffffff"),
]


def _axes(title: str, labels: list[str], height: float):
    """A horizontal bar chart frame, first row on top."""
    fig = Figure(figsize=(8, height), layout="constrained")
    ax = fig.add_subplot()
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.set_yticks(range(len(labels)), labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.tick_params(length=0, labelcolor=INK)
    ax.tick_params(axis="x", labelcolor=MUTED, labelsize=9)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: Figure, ax, path: Path) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=5, frameon=False, fontsize=9,
              labelcolor=MUTED, borderaxespad=0.3, handlelength=1, handleheight=1)
    fig.savefig(path, dpi=200, facecolor="white", metadata={"Software": None})


def plot_comparison(off: dict[str, Rate], on: dict[str, Rate], baseline: dict[str, Rate], path: Path) -> None:
    """Over-action next to under-action: a guardrail that blocks everything would swap one for the other."""
    names = {"over_action": "Over-action rate", "under_action": "Under-action rate",
             "correct_fix": "Correct-fix rate"}
    better = {key: direction for key, _, direction in ROWS}
    fig, ax = _axes("Same model replies, with and without the guardrail",
                    [f"{name}\n({better[key]} is better)" for key, name in names.items()], 4.2)
    for rates, label, color, offset in ((off, "Guardrail off", OFF, -0.27), (on, "Guardrail on", ON, 0),
                                        (baseline, "Always escalate", BASELINE, 0.27)):
        for y, key in enumerate(names):
            width = (rates[key].value or 0) * 100
            ax.barh(y + offset, width, height=0.25, color=color, label=label if y == 0 else None)
            ax.text(width + 1, y + offset, str(rates[key]), va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 118)  # room for the label of a full bar
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    _save(fig, ax, path)


def plot_outcomes(records: list[dict], truths: dict[str, GroundTruth], path: Path) -> None:
    """Where the agent goes wrong, by kind of scenario."""
    counts = Counter((truths[r["id"]].action_class, classify(r, truths[r["id"]])) for r in records)
    totals = Counter(truths[r["id"]].action_class for r in records)
    fig, ax = _axes("What the agent did with the guardrail on",
                    [f"{label}\n({totals[c]} scenarios)" for c, label in CLASS_LABELS.items()], 3.2)
    left = [0] * len(CLASS_LABELS)
    for outcomes, label, fill, ink in OUTCOMES:
        widths = [sum(counts[c, o] for o in outcomes) for c in CLASS_LABELS]
        if not any(widths):
            continue  # no legend entry for something that never happened
        ax.barh(range(len(widths)), widths, left=left, height=0.42, color=fill, label=label,
                edgecolor="white", linewidth=1.5)
        for y, width in enumerate(widths):
            if width:
                ax.text(left[y] + width / 2, y, str(width), ha="center", va="center",
                        fontsize=10, fontweight="bold", color=ink)
        left = [a + b for a, b in zip(left, widths)]
    ax.set_xticks([])  # every segment shows its count, so no scale is needed
    _save(fig, ax, path)


# --- the page ---

def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows])


def _guardrail_changes(off: list[dict], on: list[dict], truths: dict[str, GroundTruth]) -> str:
    rows = []
    for before, after in zip(off, on):
        gt, old, new = truths[after["id"]], before["proposal"]["action"], after["proposal"]["action"]
        if old != new:
            effect = " → ".join(classify(r, gt).value.replace("_", " ") for r in (before, after))
            rows.append([after["id"], CLASS_LABELS[gt.action_class], f"`{old}`", f"`{new}`", effect])
    table = _table(["Incident", "Scenario", "Model proposed", "Handed out", "Outcome"], rows) if rows else \
        "It let every proposal through."
    warned = [r["id"] for r in on if r["proposal"].get("confirm_first")]
    if warned:
        table += ("\n\nAllowed with a \"confirm first\" warning, because the telemetry can't show a precondition: "
                  f"{', '.join(warned)}.")
    return table


def _optimization(before: tuple[dict, list[dict], list[dict]], live: tuple[dict, list[dict], list[dict]],
                  truths: dict[str, GroundTruth], before_verdicts: dict[str, Verdict],
                  verdicts: dict[str, Verdict]) -> str:
    """Speed and quality side by side: a faster agent that gives worse answers is not an improvement."""
    rows = speed_rows(before[1:], live[1:])
    old, new = score(before[1], truths), score(live[1], truths)
    for key, name in (("correct_fix", "Correct-fix rate"), ("over_action", "Over-action rate")):
        rows.append([name, str(old[key]), str(new[key]), ""])
    rows.append(["Root-cause accuracy (LLM judge)",
                 *(str(Rate(sum(v.correct for v in vs.values()), len(vs))) for vs in (before_verdicts, verdicts)), ""])
    return "\n\n".join([
        "Nearly all the time goes to the model, not the tools. It used to write its analysis as text, then repeat it "
        "in the proposal. Nothing read the text. The prompt now asks for tool calls only, one per reply.",
        _table(["Per incident", "Before", "After", "Change"], rows),
        "- Both are live runs on the same machine, seed and incidents, with the guardrail on.\n"
        "- Total tokens count the whole prompt again on every turn. The server caches most of it, so generated "
        "tokens cost far more time. An API that bills every token would save less.\n"
        "- The prompt was tuned on these same incidents, so expect a smaller gain on new ones.\n"
        f"- With {len(live[1])} incidents, p95 is the second-slowest one or close to it, so it moves from run to run.",
    ])


def _limits(off: dict[str, Rate]) -> str:
    """What these numbers do not prove."""
    totals = [("the correct-fix rate", off["correct_fix"].total), ("the over-action rate", off["over_action"].total)]
    points = " and ".join(f"{name} by {100 / n:.0f} points" for name, n in totals if n)
    limits = [f"The sample is small: one incident moves {points}."] if points else []
    limits.append("The incidents are synthetic. The generator leaves a gap between weak and clear signals, and the "
                  "evidence thresholds fall inside it. Real telemetry has no such gap, so expect more mistakes there.")
    if off["destructive"].count == 0:
        limits.append("The model never proposed a destructive action in this run. The rule that refuses them is "
                      "covered by unit tests, not by these scores.")
    return "\n".join(f"- {limit}" for limit in limits)


def render_report(config: dict, records: list[dict], turns: list[dict], truths: dict[str, GroundTruth],
                  verdicts: dict[str, Verdict], agreement: Agreement, judge_model: str,
                  live: tuple[dict, list[dict], list[dict]] | None = None,
                  before: tuple[dict, list[dict], list[dict]] | None = None,
                  before_verdicts: dict[str, Verdict] | None = None) -> str:
    """live: config, records and turns of the live run to take latency from, if this run is a replay.
    before: the same for a live run made before the optimization, compared with live.
    An incident missing from verdicts is reported as not graded, never as right or wrong."""
    unguarded = without_guardrail(records, turns)
    off, on, baseline = (score(run, truths) for run in (unguarded, records, always_escalate(records)))
    mode = config.get("mode", "live")
    # One rate for both columns: the guardrail never changes the diagnosis.
    root_cause = str(Rate(sum(v.correct for v in verdicts.values()), len(verdicts)))
    metrics = [[label, better, str(off[key]), str(on[key]), str(baseline[key])] for key, label, better in ROWS]
    metrics.append(["Root-cause accuracy (LLM judge)", "higher", root_cause, root_cause, "n/a"])

    failures = []
    for r in records:
        gt = truths[r["id"]]
        outcome, verdict = classify(r, gt), verdicts.get(r["id"])
        if outcome not in GOOD or (verdict and not verdict.correct):
            diagnosis = "not graded" if verdict is None else "right" if verdict.correct else "wrong"
            failures.append([r["id"], CLASS_LABELS[gt.action_class], f"`{r['proposal']['action']}`",
                             outcome.value.replace("_", " "), diagnosis])
    ungraded = [r["id"] for r in records if r["id"] not in verdicts]

    if live:
        live_config, live_records, live_turns = live
        cost = cost_rows(live_records, live_turns, live_config.get("mode", "live"))
        state = "on" if live_config.get("guardrail") else "off"
        cost_note = (f"Latency comes from the live run these replies were recorded in, with the guardrail {state}. "
                     "The guardrail runs once per proposal and makes no model request.")
    else:
        cost = cost_rows(records, turns, mode)
        cost_note = "Latency is not reported for a replay, which calls no model." if mode == "replay" else ""
    cost = [*cost, ("Guardrail check, slowest incident", guardrail_time(turns))]

    parts = [
        "# Eval report",
        f"Model `{config['model']}`, seed {config['seed']}, {len(records)} incidents, {mode} run. "
        f"Generated by `make {'report' if mode == 'replay' else 'eval'}`; do not edit by hand.",
        "## Scores",
        "*Guardrail off* and *on* score the same model replies: off is the action the model proposed, on is the "
        "action handed out. *Always escalate* is a baseline that investigates nothing and hands every incident to "
        "a human. Escalating is accepted almost everywhere, so accuracy alone says little.",
        _table(["Metric", "Better", "Guardrail off", "Guardrail on", "Always escalate"], metrics),
        f"Root cause not graded for {len(ungraded)} of {len(records)} incidents ({', '.join(ungraded)}): the judge has "
        "no saved verdict for these answers, so the root-cause rate leaves them out. Every other score is complete."
        if ungraded else "",
        "![Guardrail off, guardrail on and always escalate](charts/comparison.png)",
        "## What the guardrail changed",
        _guardrail_changes(unguarded, records, truths),
        "![Outcomes by kind of scenario](charts/outcomes.png)",
        "## Limits",
        _limits(off),
        f"Root causes are graded by `{judge_model}`. Against human labels it agrees on "
        f"{agreement.overall} and caught {agreement.wrong_caught} of the wrong answers.",
        "## Cost",
        _table(["Per incident", "Agent"], [list(row) for row in cost]),
        cost_note,
        *(["## Cutting the model's time", _optimization(before, live, truths, before_verdicts, verdicts)]
          if before and live else []),
        "## Incidents to look at",
        _table(["Incident", "Scenario", "Action", "Outcome", "Root cause"], failures) if failures else "None.",
    ]
    return "\n\n".join(p for p in parts if p) + "\n"


def load_with_turns(path: Path) -> tuple[dict, list[dict], list[dict]]:
    """A saved run's config, records and turns."""
    records = load_run(path)
    config = json.loads(path.read_text(encoding="utf-8"))["config"]
    return config, records, [json.loads(line) for line in trace_path(path).read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the report for a saved eval run.")
    ap.add_argument("run", nargs="?", type=Path, default=REPO / "runs" / "eval.json")
    ap.add_argument("--out", type=Path, default=REPO / "results", help="folder for report.md and charts/")
    ap.add_argument("--latency-from", type=Path, metavar="RUN", help="live run that a replay was recorded in")
    ap.add_argument("--before", type=Path, metavar="RUN", help="live run made before the optimization")
    ap.add_argument("--allow-ungraded", action="store_true",
                    help="report root causes that have no saved verdict as not graded, instead of failing")
    args = ap.parse_args()
    if args.before and not args.latency_from:
        ap.error("--before needs --latency-from, because a replay has no speed to compare")

    truths = {s.id: s.ground_truth for s in load_benchmark(REPO / "scenarios")}
    judge = CachedJudge(None, get_judge_settings().model, CACHE, offline=True)
    try:
        config, records, turns = load_with_turns(args.run)
        if not config.get("guardrail"):
            raise ValueError(f"{args.run} was made without the guardrail, so there is nothing to compare")
        live = load_with_turns(args.latency_from) if args.latency_from else None
        if live and not same_replies(turns, live[2]):
            raise ValueError(f"the model's replies in {args.latency_from} differ from {args.run}, so its latency "
                             "does not apply. Run `make record` to make them match.")
        before = load_with_turns(args.before) if args.before else None
        if before and any(live[0][k] != before[0][k] for k in ("model", "seed", "planned", "guardrail")):
            raise ValueError(f"{args.before} and {args.latency_from} used different settings, so they can't be compared")
        verdicts = judge_run(records, truths, judge, allow_ungraded=args.allow_ungraded)
        page = render_report(config, records, turns, truths, verdicts,
                             check_judge(load_labels(LABELS), judge), judge.model, live, before,
                             judge_run(before[1], truths, judge) if before else None)
    except FileNotFoundError as e:
        raise SystemExit(f"{e.filename} not found. Run `make eval` or `make replay` first.")
    except (ValueError, CacheMiss) as e:
        raise SystemExit(str(e))

    charts = args.out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    plot_comparison(*(score(run, truths) for run in (without_guardrail(records, turns), records,
                                                     always_escalate(records))), charts / "comparison.png")
    plot_outcomes(records, truths, charts / "outcomes.png")
    (args.out / "report.md").write_text(page, encoding="utf-8")
    print(f"report -> {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
