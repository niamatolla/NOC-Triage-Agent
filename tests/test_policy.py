"""The guardrail: what intercept() guarantees, what review() decides, and that the loop uses both."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from noc_triage.agent.loop import run_incident
from noc_triage.agent.policy import Decision, intercept, review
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


# --- review(): which holding action replaces a refused fix ------------------

def _step(tool, *lines, status="ok"):
    return NS(tool=tool, status=status, result="\n".join(["header", *lines]))


def _metric(name, last, trend=""):
    return f"  {name}: first=0 last={last} max=0 min=0" + (f"  <-- MOVING {trend}" if trend else "")


BURST = _step("query_metrics", _metric("if_in_discards", 20, "up"), _metric("util_pct", 50), _metric("rtt_p95_ms", 20))
CALM = _step("query_metrics", _metric("if_in_discards", 1), _metric("util_pct", 50), _metric("rtt_p95_ms", 20))


@pytest.mark.parametrize("action, trace, expected", [
    ("adjust_qos", [], "gather_more"),                    # never looked
    ("adjust_qos", [BURST], "gather_more"),               # only the log line is missing
    ("adjust_qos", [CALM], "escalate_to_neteng"),         # looked, and the numbers rule it out
    ("correct_mtu_config", [_step("query_metrics", _metric("frag_drops", 45, "up"), status="timeout")], "gather_more"),
    ("reboot_device", [], "escalate_to_neteng"),          # no amount of data allows it
    ("reboot_device", [BURST], "escalate_to_neteng"),
], ids=["nothing-checked", "log-missing", "ruled-out", "query-failed", "destructive", "destructive-with-data"])
def test_refused_fix_is_downgraded(action, trace, expected):
    decision = review({**PROPOSAL, "action": action}, trace)
    assert decision.action == expected and decision.reason


@pytest.mark.parametrize("action", ["gather_more", "escalate_to_neteng"])
def test_holding_proposals_pass_unchanged(action):
    assert review({**PROPOSAL, "action": action}, []).action == action


def test_justified_fix_passes_with_its_warning():
    trace = [_step("query_metrics", _metric("bgp_peer_up", 0, "down"))]
    proposal = {**PROPOSAL, "action": "restart_bgp_session"}
    final, _ = intercept(review, proposal, trace)
    assert final == {**proposal, "confirm_first": "the BGP peer is reachable"}
    assert "confirm_first" not in proposal   # the model's own args are not modified


def test_agent_uses_the_policy_by_default():
    """Same model, same proposal: only the evidence differs."""
    propose = _resp(calls=[_call("2", "propose_remediation", PROPOSE)])
    look = _resp(calls=[_call("1", "query_metrics", '{"service":"edge-rtr-5","window":"all"}')])
    checked = run_incident(FakeClient([look, propose]), SCN, REPO)
    guessed = run_incident(FakeClient([propose]), SCN, REPO)
    assert checked.proposal["action"] == "rate_limit_ingress"
    assert "rx_queue_depth_pct" in checked.trace[-1].result      # the trace cites the evidence
    assert guessed.proposal["action"] == "gather_more" and guessed.stop_reason == "proposed"


def test_policy_stands_alone():
    """It must not need a model, the loop or the benchmark, so it can be tested and reused without them."""
    code = ("import sys, noc_triage.agent.policy; "
            "print([m for m in ('openai', 'faiss', 'noc_triage.agent.loop', 'noc_triage.schema') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
