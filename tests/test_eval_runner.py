"""Eval runner tests with a scripted fake model. No server, no network."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from noc_triage.agent.loop import SYSTEM_PROMPT, TOOL_CALLS_ONLY
from noc_triage.eval.runner import load_benchmark, run_benchmark

REPO = Path(__file__).resolve().parents[1]
PROPOSE = '{"root_cause":"x","action":"rate_limit_ingress","justification":"y"}'


def _reply(*calls, usage=None):
    """A model reply holding (name, arguments) tool calls, or prose if there are none."""
    tcs = [NS(id=str(i), function=NS(name=n, arguments=a)) for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(message=NS(content=None, tool_calls=tcs))], usage=usage)


class FakeClient:
    def __init__(self, scripted):
        self.requests = []
        self._q = list(scripted)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        item = self._q.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _run(tmp_path, scripted, only, **kw):
    client, out = FakeClient(scripted), tmp_path / "new_dir" / "eval.json"
    records = run_benchmark(client, load_benchmark(REPO / "scenarios", only), REPO, out,
                            model="m", seed=7, **kw)
    return client, records, json.loads(out.read_text())


def test_benchmark_loads_all_scenarios_in_order():
    ids = [s.id for s in load_benchmark(REPO / "scenarios")]
    assert len(ids) == 25 and ids == sorted(ids)


def test_unknown_id_is_rejected():
    with pytest.raises(ValueError, match="inc-999"):
        load_benchmark(REPO / "scenarios", ["inc-100", "inc-999"])


def test_empty_benchmark_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no scenarios"):
        load_benchmark(tmp_path)


def test_results_and_config_are_saved(tmp_path):
    _, records, saved = _run(tmp_path, [_reply(("propose_remediation", PROPOSE))], ["inc-100"])
    assert saved["config"] == {"model": "m", "seed": 7, "planned": 1, "mode": "live", "guardrail": True,
                               "tool_calls_only": True}
    assert saved["incidents"] == records
    assert records[0]["status"] == "ok"


def test_guardrail_is_on_by_default_and_can_be_turned_off(tmp_path):
    uninvestigated = lambda: [_reply(("propose_remediation", PROPOSE))]
    _, on, _ = _run(tmp_path, uninvestigated(), ["inc-100"])
    _, off, saved = _run(tmp_path, uninvestigated(), ["inc-100"], guardrail=None)
    assert on[0]["proposal"]["action"] == "gather_more"
    assert off[0]["proposal"]["action"] == "rate_limit_ingress" and saved["config"]["guardrail"] is False


def test_seed_and_zero_temperature_reach_the_model(tmp_path):
    client, _, _ = _run(tmp_path, [_reply(("propose_remediation", PROPOSE))], ["inc-100"])
    assert client.requests[0]["seed"] == 7 and client.requests[0]["temperature"] == 0


def test_tool_calls_only_is_on_by_default_and_changes_only_the_system_prompt(tmp_path):
    """Off must send exactly the old request, so the slower baseline can still be measured."""
    reply = lambda: [_reply(("propose_remediation", PROPOSE))]
    off_client, _, off = _run(tmp_path, reply(), ["inc-100"], tool_calls_only=False)
    on_client, _, on = _run(tmp_path, reply(), ["inc-100"])
    before, after = off_client.requests[0], on_client.requests[0]
    assert before["messages"][0]["content"] == SYSTEM_PROMPT
    assert after["messages"][0]["content"] == SYSTEM_PROMPT + TOOL_CALLS_ONLY
    assert after["messages"][1] == before["messages"][1]
    assert {k: v for k, v in after.items() if k != "messages"} == {k: v for k, v in before.items() if k != "messages"}
    assert (off["config"]["tool_calls_only"], on["config"]["tool_calls_only"]) == (False, True)


def test_failed_run_is_an_error_and_the_job_continues(tmp_path):
    """The loop's fallback escalation must never look like a real answer."""
    _, records, _ = _run(tmp_path, [TimeoutError("slow"), _reply(("propose_remediation", PROPOSE))],
                         ["inc-100", "inc-101"])
    assert [r["status"] for r in records] == ["error", "ok"]
    assert records[0]["proposal"]["action"] == "escalate_to_neteng"
    assert "slow" in records[0]["error"]


def test_malformed_call_is_not_a_used_tool(tmp_path):
    _, records, _ = _run(tmp_path, [_reply(("lookup_runbook", "{bad")),
                                    _reply(("propose_remediation", PROPOSE))], ["inc-100"])
    assert records[0]["tools_used"] == ["propose_remediation"]
    assert records[0]["malformed"] == 1


def test_crash_keeps_earlier_results(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, [_reply(("propose_remediation", PROPOSE)), KeyboardInterrupt()],
             ["inc-100", "inc-101"])
    saved = json.loads((tmp_path / "new_dir" / "eval.json").read_text())
    assert [r["id"] for r in saved["incidents"]] == ["inc-100"]
    assert saved["config"]["planned"] == 2


def _traces(tmp_path):
    lines = (tmp_path / "new_dir" / "eval.traces.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_trace_has_one_line_per_model_request(tmp_path):
    """Two calls in one reply share its tokens, so tokens are never counted twice."""
    _run(tmp_path, [
        _reply(("query_metrics", '{"service":"edge-rtr-5","window":"all"}'),
               ("lookup_runbook", '{"symptom":"discards"}'),
               usage=NS(prompt_tokens=100, completion_tokens=20)),
        _reply(("propose_remediation", PROPOSE), usage=NS(prompt_tokens=300, completion_tokens=40)),
    ], ["inc-100"])
    first, last = _traces(tmp_path)
    assert (first["id"], first["step"], last["step"]) == ("inc-100", 1, 2)
    assert (first["prompt_tokens"], first["completion_tokens"]) == (100, 20)
    assert [c["tool"] for c in first["calls"]] == ["query_metrics", "lookup_runbook"]
    assert first["calls"][0]["args"] == {"service": "edge-rtr-5", "window": "all"}
    assert "device=" in first["calls"][0]["result"]
    assert first["latency_ms"] >= 0 and first["calls"][0]["latency_ms"] > 0


def test_trace_keeps_prose_replies_and_missing_usage(tmp_path):
    """A reply with no tool call still costs time and tokens. Unknown usage is null, not 0."""
    _run(tmp_path, [_reply(), _reply(("propose_remediation", PROPOSE))], ["inc-100"])
    prose, _ = _traces(tmp_path)
    assert prose["calls"] == [] and prose["prompt_tokens"] is None


def test_trace_keeps_malformed_arguments(tmp_path):
    _run(tmp_path, [_reply(("lookup_runbook", "{bad")), _reply(("propose_remediation", PROPOSE))],
         ["inc-100"])
    call = _traces(tmp_path)[0]["calls"][0]
    assert (call["status"], call["raw_args"]) == ("malformed", "{bad")


def test_trace_records_a_failed_model_request(tmp_path):
    _run(tmp_path, [TimeoutError("slow")], ["inc-100"])
    (turn,) = _traces(tmp_path)
    assert "slow" in turn["error"] and turn["calls"] == []


def test_rerun_replaces_old_traces(tmp_path):
    for _ in range(2):
        _run(tmp_path, [_reply(("propose_remediation", PROPOSE))], ["inc-100"])
    assert len(_traces(tmp_path)) == 1
