"""Record-replay tests. The "model" is scripted, so there is no server and no network."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletion

from noc_triage.agent import loop
from noc_triage.agent.telemetry import TelemetrySource
from noc_triage.eval import runner
from noc_triage.eval.recording import RecordingClient, ReplayClient, ReplayMiss, request_key

QUERY = ("query_metrics", '{"service":"edge-rtr-5","window":"all"}')
PROPOSE = ("propose_remediation", '{"root_cause":"x","action":"rate_limit_ingress","justification":"y"}')


def _reply(name, arguments):
    return ChatCompletion.model_validate({
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": "t", "type": "function",
                            "function": {"name": name, "arguments": arguments}}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    })


class FakeModel:
    """Investigates once, then proposes, for every incident."""

    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail
        self.chat = NS(completions=NS(create=self._create))
        self.models = NS(list=lambda: NS(data=[NS(id="models/real.gguf")]))

    def _create(self, **request):
        self.calls += 1
        if self.fail:
            raise TimeoutError("slow")
        return _reply(*(QUERY if len(request["messages"]) == 2 else PROPOSE))


@pytest.fixture
def cli(tmp_path, monkeypatch):
    """Run the real command line against temporary files. model=None means no model is allowed."""
    def run(*args, model=None):
        def connect(_settings):
            assert model, "a replay must not connect to a model"
            return model

        monkeypatch.setattr(runner, "make_client", connect)
        monkeypatch.setattr(sys, "argv", ["runner", "--out", str(tmp_path / "out.json"),
                                          "--recording", str(tmp_path / "rec.json"), *args])
        runner.main()
        return json.loads((tmp_path / "out.json").read_text())
    return run


def _without_timings(run):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in run["incidents"]]


def _traces(tmp_path):
    turns = [json.loads(line) for line in (tmp_path / "out.traces.jsonl").read_text().splitlines()]
    for turn in turns:
        for timed in (turn, *turn["calls"]):
            del timed["latency_ms"]
    return turns


def test_replay_gives_the_recorded_run_without_a_model(cli, tmp_path):
    recorded, recorded_traces = cli("--record", model=FakeModel()), _traces(tmp_path)
    replayed = cli("--replay")
    assert len(replayed["incidents"]) == 25
    assert _without_timings(replayed) == _without_timings(recorded)
    assert _traces(tmp_path) == recorded_traces   # includes token counts
    assert replayed["config"] == {**recorded["config"], "mode": "replay"}
    assert replayed["config"]["model"] == "real.gguf"


@pytest.mark.parametrize("change", ["prompt", "tool schema", "tool result", "seed"])
def test_replay_stops_when_the_request_changed(cli, tmp_path, monkeypatch, change):
    """A miss must stop the job. As a normal error it would become a safe-looking escalation."""
    cli("--record", model=FakeModel())
    if change == "prompt":
        monkeypatch.setattr(loop, "SYSTEM_PROMPT", loop.SYSTEM_PROMPT + " Be brief.")
    elif change == "tool schema":
        monkeypatch.setitem(loop.build_tools(None, None)[0][0]["function"], "description", "new")
    elif change == "tool result":
        monkeypatch.setattr(TelemetrySource, "query_metrics", lambda *a: "device=changed")
    with pytest.raises(SystemExit, match="replay stopped at inc-100.*make record"):
        cli("--replay", *(["--seed", "7"] if change == "seed" else []))
    assert not (tmp_path / "out.json").exists()   # no old results left to score by mistake


def test_failed_recording_keeps_the_old_one(cli, tmp_path):
    cli("--record", model=FakeModel())
    before = (tmp_path / "rec.json").read_text()
    with pytest.raises(SystemExit, match="not saving"):
        cli("--record", model=FakeModel(fail=True))
    assert (tmp_path / "rec.json").read_text() == before


def test_replay_without_a_recording_says_what_to_do(cli):
    with pytest.raises(SystemExit, match="make record"):
        cli("--replay")


def test_partial_recording_is_refused(cli, tmp_path):
    with pytest.raises(SystemExit):
        cli("--record", "--only", "inc-100", model=FakeModel())
    assert not (tmp_path / "rec.json").exists()


REQUEST = {"model": "m", "seed": 1, "temperature": 0, "tool_choice": "auto",
           "messages": [{"role": "user", "content": "a"}], "tools": []}


@pytest.mark.parametrize("field", REQUEST)
def test_every_request_field_is_part_of_the_key(field):
    assert request_key({**REQUEST, field: "changed"}) != request_key(REQUEST)


def test_repeated_request_is_asked_once(tmp_path):
    """Two different replies to one request could not both be replayed."""
    model = FakeModel()
    client = RecordingClient(model)
    first, again = (client.chat.completions.create(**REQUEST) for _ in range(2))
    assert first == again and model.calls == 1


def test_a_miss_is_not_an_ordinary_exception(tmp_path):
    path = tmp_path / "rec.json"
    RecordingClient(FakeModel()).save(path, served_model="m")
    with pytest.raises(ReplayMiss):
        try:
            ReplayClient(path).chat.completions.create(**REQUEST)
        except Exception:   # what the loop does with a failed model request
            pytest.fail("the loop would swallow this")
