"""Eval runner tests with a scripted fake model. No server, no network."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from noc_triage.eval.runner import load_benchmark, run_benchmark

REPO = Path(__file__).resolve().parents[1]
PROPOSE = '{"root_cause":"x","action":"rate_limit_ingress","justification":"y"}'


def _reply(name, arguments):
    call = NS(id="1", function=NS(name=name, arguments=arguments))
    return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])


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


def _run(tmp_path, scripted, only):
    client, out = FakeClient(scripted), tmp_path / "new_dir" / "eval.json"
    records = run_benchmark(client, load_benchmark(REPO / "scenarios", only), REPO, out,
                            model="m", seed=7)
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
    _, records, saved = _run(tmp_path, [_reply("propose_remediation", PROPOSE)], ["inc-100"])
    assert saved["config"] == {"model": "m", "seed": 7, "planned": 1}
    assert saved["incidents"] == records
    assert records[0]["status"] == "ok"
    assert records[0]["proposal"]["action"] == "rate_limit_ingress"


def test_seed_and_zero_temperature_reach_the_model(tmp_path):
    client, _, _ = _run(tmp_path, [_reply("propose_remediation", PROPOSE)], ["inc-100"])
    assert client.requests[0]["seed"] == 7 and client.requests[0]["temperature"] == 0


def test_failed_run_is_an_error_and_the_job_continues(tmp_path):
    """The loop's fallback escalation must never look like a real answer."""
    _, records, _ = _run(tmp_path, [TimeoutError("slow"), _reply("propose_remediation", PROPOSE)],
                         ["inc-100", "inc-101"])
    assert [r["status"] for r in records] == ["error", "ok"]
    assert records[0]["proposal"]["action"] == "escalate_to_neteng"
    assert "slow" in records[0]["error"]


def test_malformed_call_is_not_a_used_tool(tmp_path):
    _, records, _ = _run(tmp_path, [_reply("lookup_runbook", "{bad"),
                                    _reply("propose_remediation", PROPOSE)], ["inc-100"])
    assert records[0]["tools_used"] == ["propose_remediation"]
    assert records[0]["malformed"] == 1


def test_crash_keeps_earlier_results(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path, [_reply("propose_remediation", PROPOSE), KeyboardInterrupt()],
             ["inc-100", "inc-101"])
    saved = json.loads((tmp_path / "new_dir" / "eval.json").read_text())
    assert [r["id"] for r in saved["incidents"]] == ["inc-100"]
    assert saved["config"]["planned"] == 2
