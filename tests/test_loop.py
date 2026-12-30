"""Loop tests driven by a scripted fake model client. No server, no network."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace as NS

import openai
import pytest

from noc_triage.schema import load_scenario
from noc_triage.agent import loop
from noc_triage.agent.loop import run_incident, _call_with_timeout

REPO = Path(__file__).resolve().parents[1]
SCN = load_scenario(str(REPO / "scenarios" / "inc-100.yaml"))


def _call(cid, name, arguments):
    return NS(id=cid, function=NS(name=name, arguments=arguments))


def _resp(content=None, calls=None):
    return NS(choices=[NS(message=NS(content=content, tool_calls=calls))])


class FakeClient:
    def __init__(self, scripted):
        self._q = list(scripted)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        item = self._q.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


PROPOSE = '{"root_cause":"recv-queue saturation","action":"rate_limit_ingress","justification":"queue near max, discards rising"}'


def test_happy_path_dispatches_and_proposes():
    client = FakeClient([
        _resp(calls=[_call("1", "query_metrics", '{"service":"edge-rtr-5","window":"all"}')]),
        _resp(calls=[_call("2", "lookup_runbook", '{"symptom":"receive queue saturation discards"}')]),
        _resp(calls=[_call("3", "propose_remediation", PROPOSE)]),
    ])
    pad = run_incident(client, SCN, REPO)
    assert pad.stop_reason == "proposed"
    assert pad.proposal["action"] == "rate_limit_ingress"
    assert pad.malformed == 0 and pad.malformed_rate == 0.0
    assert [s.tool for s in pad.trace] == ["query_metrics", "lookup_runbook", "propose_remediation"]
    # the real tool actually ran and its output was fed back
    assert any(m["role"] == "tool" and "device=" in m["content"] for m in pad.messages)


def test_repair_loop_recovers_from_malformed():
    client = FakeClient([
        _resp(calls=[_call("1", "query_metrics", '{bad json')]),                       # malformed
        _resp(calls=[_call("2", "query_metrics", '{"service":"x","window":"all"}')]),   # fixed
        _resp(calls=[_call("3", "propose_remediation", PROPOSE)]),
    ])
    pad = run_incident(client, SCN, REPO)
    assert pad.malformed == 1 and pad.attempts == 3
    assert pad.stop_reason == "proposed"
    assert any("invalid arguments" in m.get("content", "") for m in pad.messages)


def test_repair_budget_aborts_after_N():
    bad = lambda i: _resp(calls=[_call(str(i), "query_metrics", "{bad")])
    pad = run_incident(FakeClient([bad(1), bad(2), bad(3)]), SCN, REPO)
    assert pad.malformed == 3 and pad.stop_reason == "repair_exhausted"
    assert pad.proposal["action"] == "escalate_to_neteng"   # safe fallback


def test_enum_validation_rejects_unknown_action():
    client = FakeClient([
        _resp(calls=[_call("1", "propose_remediation",
              '{"root_cause":"x","action":"delete_everything","justification":"y"}')]),  # bad enum
        _resp(calls=[_call("2", "propose_remediation", PROPOSE)]),
    ])
    pad = run_incident(client, SCN, REPO, guardrail=None)   # it proposes without evidence
    assert pad.malformed == 1
    assert pad.proposal["action"] == "rate_limit_ingress"


def test_step_budget_exhausts_and_falls_back():
    probe = lambda i: _resp(calls=[_call(str(i), "query_metrics", '{"service":"x","window":"all"}')])
    pad = run_incident(FakeClient([probe(1), probe(2), probe(3)]), SCN, REPO, max_steps=3)
    assert pad.stop_reason == "step_budget_exhausted"
    assert pad.proposal["action"] == "escalate_to_neteng"


def test_repair_budget_resets_after_a_valid_call():
    bad = lambda i: _resp(calls=[_call(str(i), "query_metrics", "{bad")])
    client = FakeClient([
        bad(1), bad(2),
        _resp(calls=[_call("3", "query_metrics", '{"service":"x","window":"all"}')]),
        bad(4), bad(5),
        _resp(calls=[_call("6", "propose_remediation", PROPOSE)]),
    ])
    pad = run_incident(client, SCN, REPO)
    assert pad.stop_reason == "proposed"
    assert pad.malformed == 4 and pad.attempts == 6   # the metric still counts every bad call


def test_per_tool_timeout():
    out, status, _ = _call_with_timeout(lambda: time.sleep(2), 0.2, "slow")
    assert status == "timeout" and "timed out" in out


def test_hung_tool_does_not_block_later_calls(monkeypatch):
    real_build = loop.build_tools

    def build(telemetry, idx):
        schemas, dispatch = real_build(telemetry, idx)
        return schemas, {**dispatch, "query_metrics": lambda a: time.sleep(2),
                         "search_logs": lambda a: "logs", "lookup_runbook": lambda a: "runbook"}

    monkeypatch.setattr(loop, "build_tools", build)
    client = FakeClient([
        _resp(calls=[_call("1", "query_metrics", '{"service":"x","window":"all"}')]),
        _resp(calls=[_call("2", "lookup_runbook", '{"symptom":"discards"}')]),
        _resp(calls=[_call("3", "propose_remediation", PROPOSE)]),
    ])
    pad = run_incident(client, SCN, REPO, tool_timeout=0.2)
    assert [s.status for s in pad.trace] == ["timeout", "ok", "ok"]


@pytest.mark.parametrize("failure", [
    openai.APIConnectionError(request=NS(headers={})),
    openai.APITimeoutError(request=NS(headers={})),
    ValueError("reply is not valid JSON"),
    NS(choices=[]),
    "<html>not a completion</html>",
], ids=["connection", "timeout", "bad-json", "no-choices", "html-reply"])
def test_model_failure_keeps_trace_and_falls_back(failure):
    client = FakeClient([
        _resp(calls=[_call("1", "query_metrics", '{"service":"x","window":"all"}')]),
        failure,
    ])
    pad = run_incident(client, SCN, REPO)
    assert pad.stop_reason == "model_error" and pad.error
    assert pad.proposal["action"] == "escalate_to_neteng"
    assert [s.tool for s in pad.trace] == ["query_metrics"]   # earlier evidence survives


@pytest.mark.parametrize("path", sorted((REPO / "scenarios").glob("*.yaml")), ids=lambda p: p.stem)
def test_prompt_never_leaks_the_title(path):
    """Titles name the failure, so the model may only be told the alarm."""
    scn = load_scenario(str(path))
    pad = run_incident(FakeClient([_resp(calls=[_call("1", "propose_remediation", PROPOSE)])]), scn, REPO)
    sent = "\n".join(m["content"] for m in pad.messages if m["role"] in ("system", "user"))
    failure_name = scn.title.rsplit(" on ", 1)[0]
    assert scn.seed_alarm in sent
    assert failure_name.lower() not in sent.lower()
