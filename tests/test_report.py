"""Report tests: the numbers it adds, and that it never hides a failure or calls a model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from noc_triage.eval import report, runner
from noc_triage.eval.judge import Agreement, Verdict
from noc_triage.eval.report import cost_rows, percentile, render_report
from noc_triage.eval.runner import load_benchmark
from noc_triage.eval.scorer import Rate

REPO = Path(__file__).resolve().parents[1]
TRUTHS = {s.id: s.ground_truth for s in load_benchmark(REPO / "scenarios")}
RIGHT, WRONG = Verdict(True, ""), Verdict(False, "")


def rec(id, action, status="ok", seconds=10.0):
    return {"id": id, "status": status, "tools_used": ["lookup_runbook"], "seconds": seconds,
            "proposal": {"action": action}}


def turn(id, model_ms=900.0, tool_ms=100.0, prompt=100, completion=20):
    return {"id": id, "latency_ms": model_ms, "calls": [{"latency_ms": tool_ms}],
            "prompt_tokens": prompt, "completion_tokens": completion}


def page(records, verdicts, mode="live"):
    return render_report({"model": "m", "seed": 42, "mode": mode}, records, [turn(r["id"]) for r in records],
                         TRUTHS, verdicts, Agreement(Rate(23, 25), Rate(4, 4), []), "judge-m")


def test_percentile_is_a_measured_value():
    assert percentile([30, 10, 20], 0.50) == 20
    assert percentile(list(range(1, 26)), 0.95) == 24
    assert percentile([7], 0.95) == 7


def test_cost_adds_up_all_the_turns_of_an_incident():
    rows = dict(cost_rows([rec("a", "x", seconds=2), rec("b", "x", seconds=4)],
                          [turn("a"), turn("a"), turn("b")], "live"))
    assert rows == {"Latency p50 per incident": "2.0 s", "Latency p95 per incident": "4.0 s",
                    "Share of time spent in tools": "10.00%", "Mean tokens per incident": "180"}


def test_a_failed_run_does_not_make_the_agent_look_faster_or_cheaper():
    good, failed = rec("a", "x", seconds=40), rec("b", "x", status="error", seconds=0.1)
    failed_turn = turn("b", 1.0, 0.0, None, None)
    assert cost_rows([good, failed], [turn("a"), failed_turn], "live") == cost_rows([good], [turn("a")], "live")


def test_replay_reports_tokens_but_no_latency():
    rows = dict(cost_rows([rec("a", "x")], [turn("a")], "replay"))
    assert rows["Latency p95 per incident"] == "n/a" and rows["Mean tokens per incident"] == "120"


def test_unknown_tokens_are_not_counted_as_zero():
    rows = dict(cost_rows([rec("a", "x")], [turn("a"), turn("a", prompt=None)], "live"))
    assert rows["Mean tokens per incident"] == "n/a"


def test_cost_when_every_run_failed():
    assert {v for _, v in cost_rows([rec("a", "x", status="error")], [turn("a")], "live")} == {"n/a"}


def test_page_lists_every_kind_of_failure():
    records = [rec("inc-100", "rate_limit_ingress"),             # all correct
               rec("inc-101", "adjust_qos"),                     # right action, wrong diagnosis
               rec("inc-105", "adjust_qos"),                     # over-action
               rec("inc-116", "escalate_to_neteng", "error")]    # failed run
    text = page(records, {"inc-100": RIGHT, "inc-101": WRONG, "inc-105": RIGHT, "inc-116": WRONG})
    listed = text.split("## Incidents to look at")[1]
    assert [i for i in ("inc-100", "inc-101", "inc-105", "inc-116") if i in listed] == \
        ["inc-101", "inc-105", "inc-116"]
    assert "over action" in listed and "error" in listed
    assert "| Root-cause accuracy (LLM judge) | higher | 2/4 (50%) | n/a |" in text


def test_page_without_failures_says_so():
    text = page([rec("inc-100", "rate_limit_ingress")], {"inc-100": RIGHT})
    assert text.rstrip().endswith("None.")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["prog", *map(str, args)])
        module.main()
    return run


def test_committed_recording_gives_the_same_report_every_time(cli, tmp_path):
    """The whole offline path: replay, score, saved verdicts, page and charts."""
    outputs = []
    for name in ("first", "second"):
        out = tmp_path / name
        cli(runner, "--replay", "--out", out / "run.json")
        cli(report, out / "run.json", "--out", out)
        outputs.append([(out / f).read_bytes() for f in
                        ("report.md", "charts/comparison.png", "charts/outcomes.png")])
    assert outputs[0] == outputs[1]
    assert outputs[0][1].startswith(b"\x89PNG") and b"25 incidents, replay run" in outputs[0][0]


def test_unjudged_diagnosis_stops_the_report(cli, tmp_path):
    run = tmp_path / "run.json"
    cli(runner, "--replay", "--only", "inc-100", "--out", run)
    saved = json.loads(run.read_text())
    saved["incidents"][0]["proposal"]["root_cause"] = "never judged"
    run.write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="make judge"):
        cli(report, run, "--out", tmp_path)
    assert not (tmp_path / "report.md").exists()


def test_missing_run_says_what_to_do(cli, tmp_path):
    with pytest.raises(SystemExit, match="make eval"):
        cli(report, tmp_path / "none.json")
