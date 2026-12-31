"""Report tests: the numbers it adds, and that it never hides a failure or calls a model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from noc_triage.eval import report, runner
from noc_triage.eval.judge import Agreement, Verdict
from noc_triage.eval.report import cost_rows, guardrail_time, percentile, render_report
from noc_triage.eval.runner import load_benchmark
from noc_triage.eval.scorer import Rate, score, without_guardrail

REPO = Path(__file__).resolve().parents[1]
TRUTHS = {s.id: s.ground_truth for s in load_benchmark(REPO / "scenarios")}
RIGHT, WRONG = Verdict(True, ""), Verdict(False, "")


def rec(id, action, status="ok", seconds=10.0):
    return {"id": id, "status": status, "tools_used": ["lookup_runbook"], "seconds": seconds,
            "proposal": {"action": action, "root_cause": "x"}}


def turn(id, model_ms=900.0, tool_ms=100.0, prompt=100, completion=20):
    return {"id": id, "latency_ms": model_ms, "calls": [{"tool": "query_metrics", "args": {}, "status": "ok", "latency_ms": tool_ms}],
            "prompt_tokens": prompt, "completion_tokens": completion, "step": 1}


def page(records, verdicts, mode="live"):
    return render_report({"model": "m", "seed": 42, "mode": mode, "guardrail": True}, records, [turn(r["id"]) for r in records],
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
    assert "| Root-cause accuracy (LLM judge) | higher | 2/4 (50%) | 2/4 (50%) | n/a |" in text


def propose(id, action, status="ok", ms=0.05):
    return {**turn(id), "calls": [{"tool": "propose_remediation", "args": {"action": action, "root_cause": "x"},
                                   "status": status, "latency_ms": ms}]}


def test_guardrail_off_is_the_same_as_really_turning_it_off(cli, tmp_path):
    """The off column is read from the trace. It must match a run made without the guardrail."""
    for name, flags in (("on", []), ("off", ["--no-guardrail"])):
        cli(runner, "--replay", *flags, "--out", tmp_path / f"{name}.json")
    _, on, turns = report.load_with_turns(tmp_path / "on.json")
    _, off, _ = report.load_with_turns(tmp_path / "off.json")
    derived = without_guardrail(on, turns)
    assert [(r["id"], r["status"], r["proposal"]) for r in derived] == \
        [(r["id"], r["status"], r["proposal"]) for r in off]
    assert score(derived, TRUTHS) == score(off, TRUTHS) != score(on, TRUTHS)


def test_off_column_skips_calls_that_were_never_a_proposal():
    fallback = rec("a", "escalate_to_neteng", "error")
    assert without_guardrail([fallback], [turn("a"), propose("a", "x", "malformed")]) == [fallback]


def test_a_broken_guardrail_does_not_hide_what_the_model_proposed():
    off = without_guardrail([rec("a", "escalate_to_neteng", "error")], [propose("a", "adjust_qos", "error")])
    assert off[0]["status"] == "ok" and off[0]["proposal"]["action"] == "adjust_qos"


def test_page_shows_both_columns_and_each_change():
    records = [rec("inc-100", "rate_limit_ingress"), rec("inc-105", "escalate_to_neteng")]
    turns = [propose("inc-100", "rate_limit_ingress"), propose("inc-105", "adjust_qos")]
    text = render_report({"model": "m", "seed": 42, "guardrail": True}, records, turns, TRUTHS,
                         {"inc-100": RIGHT, "inc-105": RIGHT}, Agreement(Rate(23, 25), Rate(4, 4), []), "judge-m")
    assert "| Over-action rate | lower | 1/1 (100%) | 0/1 (0%) | 0/1 (0%) |" in text
    changes = text.split("## What the guardrail changed")[1].split("##")[0]
    assert "`adjust_qos` | `escalate_to_neteng` | over action → safe" in changes and "inc-100" not in changes
    assert "never proposed a destructive action" in text


def test_the_limits_do_not_claim_no_destructive_proposal_when_there_was_one():
    records, turns = [rec("inc-105", "escalate_to_neteng")], [propose("inc-105", "reboot_device")]
    text = render_report({"model": "m", "seed": 42, "guardrail": True}, records, turns, TRUTHS,
                         {"inc-105": RIGHT}, Agreement(Rate(23, 25), Rate(4, 4), []), "judge-m")
    assert "never proposed a destructive action" not in text


def test_guardrail_time_is_the_slowest_check_and_stable():
    assert guardrail_time([propose("a", "x", ms=0.05), propose("b", "x", ms=0.4)]) == "under 1 ms"
    assert guardrail_time([propose("a", "x", ms=0.05), propose("b", "x", ms=12.4)]) == "12 ms"
    assert guardrail_time([turn("a", tool_ms=500)]) == "n/a"   # other tools don't count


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


def test_ungraded_diagnoses_are_left_out_and_named(cli, tmp_path):
    """What `make eval` does: a new wording must not cost the user the whole report."""
    run = tmp_path / "run.json"
    cli(runner, "--replay", "--only", "inc-100", "inc-105", "--out", run)
    saved = json.loads(run.read_text())
    saved["incidents"][0]["proposal"]["root_cause"] = "never judged"
    run.write_text(json.dumps(saved))
    cli(report, run, "--out", tmp_path, "--allow-ungraded")
    text = (tmp_path / "report.md").read_text()
    assert "not graded for 1 of 2 incidents (inc-100)" in text
    assert "| Root-cause accuracy (LLM judge) | higher | 0/1 (0%) | 0/1 (0%) | n/a |" in text   # inc-105 is wrong
    assert "| Correct-fix rate | higher | 1/1 (100%)" in text                                   # still scored


def test_an_ungraded_diagnosis_is_never_called_right_or_wrong():
    text = page([rec("inc-100", "rate_limit_ingress"), rec("inc-105", "adjust_qos")], {})
    listed = text.split("## Incidents to look at")[1]
    assert "inc-100" not in listed and "| over action | not graded |" in listed
    assert "| Root-cause accuracy (LLM judge) | higher | n/a | n/a | n/a |" in text


def test_a_run_without_the_guardrail_is_refused(cli, tmp_path):
    cli(runner, "--replay", "--no-guardrail", "--out", tmp_path / "off.json")
    with pytest.raises(SystemExit, match="without the guardrail"):
        cli(report, tmp_path / "off.json", "--out", tmp_path)


def test_latency_comes_only_from_a_run_with_the_same_replies(cli, tmp_path):
    replay, live = tmp_path / "replay.json", tmp_path / "live.json"
    cli(runner, "--replay", "--out", replay)
    saved = json.loads(replay.read_text())   # the same replies, saved as if they had come from the model
    saved["config"].update(mode="record", guardrail=False)
    for r in saved["incidents"]:
        r["seconds"] = 40.0
    live.write_text(json.dumps(saved))
    traces = runner.trace_path(replay).read_text()

    runner.trace_path(live).write_text(traces)
    cli(report, replay, "--latency-from", live, "--out", tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "| Latency p95 per incident | 40.0 s |" in text and "with the guardrail off" in text

    runner.trace_path(live).write_text(traces.replace('"adjust_qos"', '"gather_more"'))
    with pytest.raises(SystemExit, match="differ"):
        cli(report, replay, "--latency-from", live, "--out", tmp_path)


def test_missing_run_says_what_to_do(cli, tmp_path):
    with pytest.raises(SystemExit, match="make eval"):
        cli(report, tmp_path / "none.json")


# --- before and after the model-time optimization ---

TIMING = REPO / "eval_data" / "timing"


def test_speed_rows_compare_each_run_per_incident():
    before = [rec("a", "x", seconds=40), rec("b", "x", seconds=50)], [turn("a", completion=300), turn("b", completion=100)]
    after = [rec("a", "x", seconds=20), rec("b", "x", seconds=25)], [turn("a", completion=100), turn("b", completion=60)]
    assert report.speed_rows(before, after) == [
        ["Latency p50", "40.0 s", "20.0 s", "-50%"], ["Latency p95", "50.0 s", "25.0 s", "-50%"],
        ["Slowest incident", "50.0 s", "25.0 s", "-50%"], ["Tokens generated", "200", "80", "-60%"],
        ["Total tokens, prompt included", "300", "180", "-40%"]]


@pytest.mark.parametrize("bad", [([rec("a", "x", "error", 0.1)], [turn("a")]), ([rec("a", "x")], [turn("a", prompt=None)])],
                         ids=["failed-incident", "unknown-tokens"])
def test_speed_is_not_compared_when_a_side_would_look_too_good(bad):
    with pytest.raises(ValueError, match="can't compare speed"):
        report.speed_rows(([rec("a", "x")], [turn("a")]), bad)


def test_committed_timing_matches_the_recording(cli, tmp_path):
    """What `make report` does, from committed files only, so it also works in a fresh clone."""
    cli(runner, "--replay", "--out", tmp_path / "run.json")
    cli(report, tmp_path / "run.json", "--latency-from", TIMING / "live.json", "--before", TIMING / "before.json",
        "--out", tmp_path)
    section = (tmp_path / "report.md").read_text().split("## Cutting the model's time")[1].split("\n## ")[0]
    # No exact seconds: a new recording changes them.
    assert "| Latency p95 |" in section and "| Total tokens, prompt included |" in section
    assert "n/a" not in section and "| Correct-fix rate |" in section


def test_runs_with_different_settings_are_not_compared(cli, tmp_path):
    cli(runner, "--replay", "--out", tmp_path / "run.json")
    other = json.loads((TIMING / "before.json").read_text())
    other["config"]["seed"] = 7
    (tmp_path / "other.json").write_text(json.dumps(other))
    runner.trace_path(tmp_path / "other.json").write_text(runner.trace_path(TIMING / "before.json").read_text())
    with pytest.raises(SystemExit, match="different settings"):
        cli(report, tmp_path / "run.json", "--latency-from", TIMING / "live.json", "--before", tmp_path / "other.json",
            "--out", tmp_path)
