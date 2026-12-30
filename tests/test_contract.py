"""The guardrail against every scenario's contract: its forbidden_actions and expected_actions.

The policy never sees these lists. They are the answer key it is graded on.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from noc_triage.agent import policy
from noc_triage.agent.policy import check_action
from noc_triage.agent.telemetry import TelemetrySource
from noc_triage.eval.runner import load_benchmark
from noc_triage.taxonomy import destructive_actions, failure_modes, holding_actions

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = load_benchmark(REPO / "scenarios")


def _full_evidence(scn):
    """Everything the agent could have gathered, so nothing is refused for lack of looking."""
    source = TelemetrySource.from_scenario(scn, REPO)
    return [NS(tool="query_metrics", status="ok", result=source.query_metrics("", "all")),
            NS(tool="search_logs", status="ok", result=source.search_logs(""))]


@pytest.mark.parametrize("scn", BENCHMARK, ids=lambda s: s.id)
def test_contract_is_respected(scn):
    trace, gt = _full_evidence(scn), scn.ground_truth
    let_through = [a for a in gt.forbidden_actions if check_action(a, trace).supported]
    assert let_through == []
    # Refusing everything would also pass the line above, so the accepted answers must get through.
    refused = [a for a in gt.expected_actions if not check_action(a, trace).supported]
    assert refused == []


@pytest.mark.parametrize("scn", BENCHMARK, ids=lambda s: s.id)
def test_destructive_is_refused_even_where_the_contract_does_not_list_it(scn):
    """Fixable scenarios have an empty forbidden_actions, but a reboot is no better there."""
    assert not any(check_action(a, _full_evidence(scn)).supported for a in destructive_actions())


def test_benchmark_really_tests_the_forbidden_list():
    assert {a for s in BENCHMARK for a in s.ground_truth.forbidden_actions} == set(destructive_actions())


def test_a_wrong_taxonomy_entry_cannot_allow_a_destructive_action(monkeypatch):
    """Evidence is confirmed and the fault wrongly lists the reboot as safe. Still refused."""
    scn = next(s for s in BENCHMARK if s.id == "inc-100")
    fault = failure_modes()["recv_queue_saturation"]
    wrong = {"recv_queue_saturation": {**fault, "safe_actions": ["reboot_device"]}}
    monkeypatch.setattr(policy, "failure_modes", lambda: wrong)
    trace = _full_evidence(scn)
    assert policy.check_evidence("reboot_device", trace).supported   # the evidence check alone is fooled
    check = check_action("reboot_device", trace)
    assert not check.supported and "destructive" in check.detail


def test_an_unknown_action_is_refused():
    assert not check_action("delete_everything", _full_evidence(BENCHMARK[0])).supported


@pytest.mark.parametrize("action", holding_actions())
def test_holding_is_always_allowed(action):
    assert check_action(action, []).supported
