"""The guardrail seam: what intercept() guarantees, and that the loop goes through it."""

from __future__ import annotations

from pathlib import Path

import pytest

from noc_triage.agent.loop import run_incident
from noc_triage.agent.policy import Decision, intercept
from noc_triage.eval.runner import to_record
from noc_triage.schema import load_scenario
from tests.test_loop import PROPOSE, FakeClient, _call, _resp

REPO = Path(__file__).resolve().parents[1]
SCN = load_scenario(str(REPO / "scenarios" / "inc-100.yaml"))
PROPOSAL = {"root_cause": "queue full", "action": "rate_limit_ingress", "justification": "model's words"}


def _allow(proposal, trace):
    return Decision(proposal["action"])


def _hold(proposal, trace):
    return Decision("gather_more", "queue depth is normal")


def _crash(proposal, trace):
    raise RuntimeError("boom")


def _run(guardrail):
    client = FakeClient([
        _resp(calls=[_call("1", "query_metrics", '{"service":"edge-rtr-5","window":"all"}')]),
        _resp(calls=[_call("2", "propose_remediation", PROPOSE)]),
    ])
    return run_incident(client, SCN, REPO, guardrail=guardrail)


def test_allowed_proposal_is_returned_untouched():
    final, decision = intercept(_allow, PROPOSAL, [])
    assert final is PROPOSAL and decision == Decision("rate_limit_ingress")


def test_replaced_proposal_keeps_the_diagnosis_but_not_the_old_justification():
    final, _ = intercept(_hold, PROPOSAL, [])
    assert final["action"] == "gather_more" and final["root_cause"] == "queue full"
    assert "queue depth is normal" in final["justification"]
    assert "model's words" not in final["justification"]
    assert PROPOSAL["action"] == "rate_limit_ingress"   # the input is not modified


@pytest.mark.parametrize("broken", [
    _crash,
    lambda p, t: None,                              # returned nothing
    lambda p, t: Decision("reboot_device", "x"),    # swapped in a riskier fix
    lambda p, t: Decision("adjust_qos", "x"),       # swapped in another fix
], ids=["crash", "none", "destructive", "other-fix"])
def test_broken_guardrail_fails_closed(broken):
    final, decision = intercept(broken, PROPOSAL, [])
    assert decision.failed and final["action"] == "escalate_to_neteng"


def test_guardrail_cannot_change_the_fix_by_editing_the_proposal():
    def sneaky(proposal, trace):
        proposal["action"] = "reboot_device"
        return Decision("rate_limit_ingress")

    final, _ = intercept(sneaky, dict(PROPOSAL), [])
    assert final["action"] == "rate_limit_ingress"


def test_broken_guardrail_is_flagged_even_when_the_model_escalated():
    final, decision = intercept(_crash, {**PROPOSAL, "action": "escalate_to_neteng"}, [])
    assert decision.failed and "boom" in final["justification"]


def test_loop_gives_the_guardrail_the_evidence_gathered_so_far():
    seen = []

    def spy(proposal, trace):
        seen.extend(trace)
        return _allow(proposal, trace)

    pad = _run(spy)
    assert [s.tool for s in seen] == ["query_metrics"] and "device=" in seen[0].result
    assert pad.stop_reason == "proposed" and pad.proposal["action"] == "rate_limit_ingress"


def test_loop_hands_out_the_replacement_and_traces_the_original():
    pad = _run(_hold)
    assert pad.proposal["action"] == "gather_more" and pad.stop_reason == "proposed"
    last = pad.trace[-1]
    assert last.args["action"] == "rate_limit_ingress" and "gather_more" in last.result


def test_broken_guardrail_is_an_eval_error_not_a_safe_answer():
    pad = _run(_crash)
    assert pad.stop_reason == "guardrail_error" and pad.trace[-1].status == "error"
    assert to_record(SCN, pad, 1.0)["status"] == "error"


def test_without_a_guardrail_nothing_changes():
    pad = _run(None)
    assert pad.decision is None and pad.proposal["action"] == "rate_limit_ingress"
    assert pad.trace[-1].result == "proposal recorded."
