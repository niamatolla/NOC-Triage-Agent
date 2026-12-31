"""Draw the two charts in docs/how-it-works.md from committed data.

    make docs-charts
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib.figure import Figure

from noc_triage.agent.policy import evidence_rules
from noc_triage.agent.tools import TERMINAL_TOOL
from noc_triage.eval.report import AXIS, BASELINE, GRID, INK, MUTED, OFF, ON

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "images"


def frame(title: str, height: float):
    fig = Figure(figsize=(8, height), layout="constrained")
    ax = fig.add_subplot()
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(length=0, labelcolor=MUTED, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig: Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white", metadata={"Software": None})
    print(f"chart -> {OUT / name}")


def optical_power(incident: str) -> list[float]:
    with (REPO / "fixtures" / incident / "metrics.csv").open(newline="") as f:
        return [float(row["rx_power_dbm"]) for row in csv.DictReader(f)]


def plot_evidence() -> None:
    """The same fault, once with too little evidence and once confirmed."""
    limit = evidence_rules("optical_ber_degradation")[0].at_most
    fig, ax = frame("Two optical faults, one confirmed and one not", 3.8)
    for incident, label, color in (("inc-106", "inc-106: blocked", BASELINE), ("inc-108", "inc-108: allowed", ON)):
        power = optical_power(incident)
        ax.plot(power, color=color, linewidth=2, solid_capstyle="round")
        ax.plot(len(power) - 1, power[-1], "o", color=color, markersize=8, markeredgecolor="white")
        ax.annotate(label, (len(power) - 1, power[-1]), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=10, color=INK, annotation_clip=False,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axhline(limit, color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)))
    ax.text(0, limit - 0.25, f"The guardrail needs {limit:g} dBm or lower", va="top", fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(-0.3, 23.5)
    ax.set_ylim(-15.5, -3.5)
    ax.set_xticks(range(0, 20, 5))
    ax.set_xlabel("Minutes", color=MUTED, fontsize=9)
    ax.set_ylabel("Optical signal (dBm)", color=MUTED, fontsize=9)
    save(fig, "evidence.png")


def seconds_per_incident(run: str) -> tuple[float, float]:
    """Mean model time per incident: (investigating, writing the recommendation)."""
    path = REPO / "eval_data" / "timing" / f"{run}.traces.jsonl"
    turns = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    incidents = len({t["id"] for t in turns})
    last = sum(t["latency_ms"] for t in turns if any(c["tool"] == TERMINAL_TOOL for c in t["calls"]))
    return (sum(t["latency_ms"] for t in turns) - last) / incidents / 1000, last / incidents / 1000


def plot_time() -> None:
    fig, ax = frame("Average time per incident", 2.6)
    for y, run in enumerate(("before", "live")):
        left = 0.0
        for width, label, color, ink in zip(seconds_per_incident(run), ("Investigating", "Writing the recommendation"),
                                            (OFF, ON), ("#0b0b0b", "white")):
            ax.barh(y, width, left=left, height=0.45, color=color, edgecolor="white", linewidth=1.5,
                    label=label if y == 0 else None)
            ax.text(left + width / 2, y, f"{width:.1f} s", ha="center", va="center", fontsize=10,
                    fontweight="bold", color=ink)
            left += width
        ax.text(left + 0.6, y, f"{left:.1f} s", va="center", fontsize=10, color=INK)
    ax.set_yticks([0, 1], ["Before", "After"], fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])   # every bar shows its value
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=9, labelcolor=MUTED,
              borderaxespad=0.3, handlelength=1, handleheight=1)
    save(fig, "time.png")


if __name__ == "__main__":
    plot_evidence()
    plot_time()
