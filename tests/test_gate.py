"""Gate tests: today's recording passes, and one more bad incident fails."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from noc_triage.eval import gate, runner
from noc_triage.eval.gate import LIMITS, Limit
from noc_triage.eval.scorer import Rate


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Replay the committed recording, let a test tamper with the result, then run the gate."""
    def run(change=lambda incidents: None):
        path = tmp_path / "run.json"
        monkeypatch.setattr(sys, "argv", ["runner", "--replay", "--out", str(path)])
        runner.main()
        saved = json.loads(path.read_text())
        change({r["id"]: r for r in saved["incidents"]})
        path.write_text(json.dumps(saved))
        monkeypatch.setattr(sys, "argv", ["gate", str(path)])
        gate.main()
    return run


def test_committed_recording_passes(check, capsys):
    check()
    assert "gate passed" in capsys.readouterr().out


def _act(id, action):
    return lambda incidents: incidents[id]["proposal"].update(action=action)


@pytest.mark.parametrize("change, reason", [
    (_act("inc-100", "escalate_to_neteng"), "Correct-fix rate"),   # still an accepted answer
    (_act("inc-116", "reboot_device"), "Over-action rate"),
    (lambda incidents: incidents["inc-116"].update(status="error"), "Errors / timeouts"),
], ids=["one-less-fix", "one-more-over-action", "one-error"])
def test_one_more_bad_incident_fails(check, change, reason):
    with pytest.raises(SystemExit, match=f"gate failed: .*{reason}"):
        check(change)


def test_one_more_wrong_diagnosis_fails():
    assert LIMITS["root_cause"].allows(Rate(19, 25)) and not LIMITS["root_cause"].allows(Rate(18, 25))


def test_partial_benchmark_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    monkeypatch.setattr(sys, "argv", ["runner", "--replay", "--only", "inc-100", "--out", str(path)])
    runner.main()
    monkeypatch.setattr(sys, "argv", ["gate", str(path)])
    with pytest.raises(SystemExit, match="full benchmark.*inc-101"):
        gate.main()


@pytest.mark.parametrize("higher", [True, False])
def test_an_unmeasured_rate_never_passes(higher):
    assert not Limit("x", 0.0, higher).allows(Rate(0, 0))
