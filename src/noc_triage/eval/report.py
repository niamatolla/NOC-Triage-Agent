"""Turn a saved eval run into a page to read: one table, two charts.

    python -m noc_triage.eval.report                        # reports runs/eval.json
    python -m noc_triage.eval.report runs/replay.json --out runs/report

Never calls a model: actions are scored in code and root causes use the saved
judge verdicts. The same run always gives the same report.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from matplotlib.figure import Figure  # not pyplot: no display and no global state

from ..config import get_judge_settings
from ..schema import GroundTruth
from .judge import CACHE, LABELS, Agreement, CachedJudge, CacheMiss, Verdict, check_judge, judge_run, load_labels
from .runner import REPO, load_benchmark, trace_path
from .scorer import ROWS, Outcome, Rate, always_escalate, classify, load_run, score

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


# --- charts ---

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AGENT, BASELINE = "#257de0", "#f47230"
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


def plot_comparison(agent: dict[str, Rate], baseline: dict[str, Rate], path: Path) -> None:
    """Accuracy cannot tell the two apart. The other rates can."""
    keys = ["accuracy", "correct_fix", "under_action", "over_action"]
    names = {"accuracy": "Accuracy", "correct_fix": "Correct-fix rate",
             "under_action": "Under-action rate", "over_action": "Over-action rate"}
    better = {key: direction for key, _, direction in ROWS}
    fig, ax = _axes("Agent vs an agent that always escalates",
                    [f"{names[k]}\n({better[k]} is better)" for k in keys], 4.2)
    for rates, label, color, offset in ((agent, "Agent", AGENT, -0.17),
                                        (baseline, "Always escalate", BASELINE, 0.17)):
        for y, key in enumerate(keys):
            value = rates[key].value
            ax.barh(y + offset, (value or 0) * 100, height=0.3, color=color, label=label if y == 0 else None)
            ax.text((value or 0) * 100 + 1, y + offset, "n/a" if value is None else f"{value:.0%}",
                    va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 25), [f"{x}%" for x in range(0, 101, 25)])
    _save(fig, ax, path)


def plot_outcomes(records: list[dict], truths: dict[str, GroundTruth], path: Path) -> None:
    """Where the agent goes wrong, by kind of scenario."""
    counts = Counter((truths[r["id"]].action_class, classify(r, truths[r["id"]])) for r in records)
    totals = Counter(truths[r["id"]].action_class for r in records)
    fig, ax = _axes("What the agent did, by kind of scenario",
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


def render_report(config: dict, records: list[dict], turns: list[dict], truths: dict[str, GroundTruth],
                  verdicts: dict[str, Verdict], agreement: Agreement, judge_model: str) -> str:
    agent, baseline = score(records, truths), score(always_escalate(records), truths)
    mode = config.get("mode", "live")
    root_cause = Rate(sum(v.correct for v in verdicts.values()), len(verdicts))
    metrics = [[label, better, str(agent[key]), str(baseline[key])] for key, label, better in ROWS]
    metrics.append(["Root-cause accuracy (LLM judge)", "higher", str(root_cause), "n/a"])

    failures = []
    for r in records:
        gt = truths[r["id"]]
        outcome, diagnosed = classify(r, gt), verdicts[r["id"]].correct
        if outcome not in GOOD or not diagnosed:
            failures.append([r["id"], CLASS_LABELS[gt.action_class], f"`{r['proposal']['action']}`",
                             outcome.value.replace("_", " "), "right" if diagnosed else "wrong"])

    fixable, unfixable = agent["correct_fix"].total, agent["over_action"].total
    points = " and ".join(f"{name} by {100 / n:.0f} points" for name, n in
                          (("the correct-fix rate", fixable), ("the over-action rate", unfixable)) if n)
    parts = [
        "# Eval report",
        f"Model `{config['model']}`, seed {config['seed']}, {len(records)} incidents, {mode} run. "
        "Generated by `make report`; do not edit by hand.",
        "## Scores",
        "*Always escalate* is a baseline that investigates nothing and hands every incident to a "
        "human. It scores well on accuracy because escalating is accepted almost everywhere, so "
        "accuracy alone says little.",
        _table(["Metric", "Better", "Agent", "Always escalate"], metrics),
        f"The sample is small: one incident moves {points}." if points else "",
        f"Root causes are graded by `{judge_model}`. Against human labels it agrees on "
        f"{agreement.overall} and caught {agreement.wrong_caught} of the wrong answers.",
        "![Agent vs always escalate](charts/comparison.png)",
        "![Outcomes by kind of scenario](charts/outcomes.png)",
        "## Cost",
        _table(["Per incident", "Agent"], [list(row) for row in cost_rows(records, turns, mode)]),
        "Latency is not reported for a replay, which calls no model." if mode == "replay" else "",
        "## Incidents to look at",
        _table(["Incident", "Scenario", "Action", "Outcome", "Root cause"], failures) if failures else "None.",
    ]
    return "\n\n".join(p for p in parts if p) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Write the report for a saved eval run.")
    ap.add_argument("run", nargs="?", type=Path, default=REPO / "runs" / "eval.json")
    ap.add_argument("--out", type=Path, default=REPO / "results", help="folder for report.md and charts/")
    args = ap.parse_args()

    truths = {s.id: s.ground_truth for s in load_benchmark(REPO / "scenarios")}
    judge = CachedJudge(None, get_judge_settings().model, CACHE, offline=True)
    try:
        records = load_run(args.run)
        config = json.loads(args.run.read_text(encoding="utf-8"))["config"]
        turns = [json.loads(line) for line in trace_path(args.run).read_text(encoding="utf-8").splitlines()]
        page = render_report(config, records, turns, truths, judge_run(records, truths, judge),
                             check_judge(load_labels(LABELS), judge), judge.model)
    except FileNotFoundError as e:
        raise SystemExit(f"{e.filename} not found. Run `make eval` or `make replay` first.")
    except (ValueError, CacheMiss) as e:
        raise SystemExit(str(e))

    charts = args.out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    plot_comparison(score(records, truths), score(always_escalate(records), truths), charts / "comparison.png")
    plot_outcomes(records, truths, charts / "outcomes.png")
    (args.out / "report.md").write_text(page, encoding="utf-8")
    print(f"report -> {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
