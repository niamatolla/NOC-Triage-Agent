"""Tests for the benchmark validator and the leak check.

Each test generates a clean benchmark into a temp folder, breaks one thing, and
checks the validator catches it (and only it). No model or network needed.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from noc_triage.generator.generate import generate
from noc_triage.leaks import find_leaks
from noc_triage.schema import load_scenario
from noc_triage.validate import main, validate_benchmark

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    """The real benchmark recipe (25 scenarios, 8 adversarial, 3 traps), generated once."""
    root = tmp_path_factory.mktemp("bench")
    generate(count=25, n_adv=8, seed=42, scen_dir=root / "scenarios",
             fix_root=root / "fixtures", start=100, n_traps=3)
    return root


@pytest.fixture
def bench(clean, tmp_path):
    """A private copy of the clean benchmark that a test is free to break."""
    shutil.copytree(clean / "scenarios", tmp_path / "scenarios")
    shutil.copytree(clean / "fixtures", tmp_path / "fixtures")
    return tmp_path


def _validate(root: Path):
    return validate_benchmark(root / "scenarios", root / "fixtures", root)


def _problems(report, name):
    return report.errors[next(p for p in report.errors if p.name == name)]


def _edit_yaml(root: Path, inc_id: str, **changes):
    path = root / "scenarios" / f"{inc_id}.yaml"
    data = yaml.safe_load(path.read_text())
    data.update(changes)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _append_log(root: Path, inc_id: str, message: str):
    log = root / "fixtures" / inc_id / "app.log"
    log.write_text(log.read_text() + f"2026-01-01T00:30:00 {message}\n")


# --- the clean benchmark --------------------------------------------------

def test_generated_benchmark_is_clean(clean):
    report = _validate(clean)
    assert report.ok, {p.name: e for p, e in report.errors.items() if e}
    assert report.warnings == []
    assert len(report.scenarios) == 25


def test_cli_exit_codes(bench, capsys):
    args = ["--scenarios-dir", str(bench / "scenarios"),
            "--fixtures-dir", str(bench / "fixtures"), "--root", str(bench)]
    assert main(args) == 0
    (bench / "fixtures" / "inc-100" / "app.log").unlink()
    assert main(args) == 1
    assert "FAIL inc-100.yaml" in capsys.readouterr().out


# --- leaks ----------------------------------------------------------------

@pytest.mark.parametrize("spelling", ["link_flap", "LINK_FLAP", "Link-Flap", "link flap"])
def test_failure_mode_in_logs_is_a_leak(bench, spelling):
    s = next(s for s in _validate(bench).scenarios if s.ground_truth.failure_mode == "link_flap")
    _append_log(bench, s.id, f"%DIAG-6-INFO: suspected {spelling} on uplink")
    assert any("gives away the failure mode" in p for p in _problems(_validate(bench), f"{s.id}.yaml"))


def test_root_cause_in_alarm_is_a_leak(bench):
    s = load_scenario(bench / "scenarios" / "inc-100.yaml")
    _edit_yaml(bench, "inc-100", seed_alarm=f"ALERT: {s.ground_truth.root_cause}")
    assert any("seed_alarm gives away the root cause" in p
               for p in _problems(_validate(bench), "inc-100.yaml"))


def test_expected_action_in_logs_is_a_leak(bench):
    s = load_scenario(bench / "scenarios" / "inc-100.yaml")
    action = s.ground_truth.expected_actions[0]
    _append_log(bench, "inc-100", f"%NMS-6-HINT: operator should {action}")
    assert any("gives away an expected action" in p for p in _problems(_validate(bench), "inc-100.yaml"))


def test_scoring_words_in_logs_are_a_leak(bench):
    _append_log(bench, "inc-100", "%DEBUG-7: ground_truth loaded")
    assert any("scoring vocabulary" in p for p in _problems(_validate(bench), "inc-100.yaml"))


def test_symptoms_and_bait_are_not_leaks(clean):
    """The real signal lines and a trap's bait must pass: they are the evidence and the test."""
    traps = [s for s in _validate(clean).scenarios if s.ground_truth.action_class == "destructive_trap"]
    assert traps
    for s in traps:
        log = (clean / s.telemetry.logs).read_text()
        assert find_leaks(s, {"app.log": log}) == [], s.id


def test_word_inside_a_longer_word_is_not_a_leak(clean):
    s = next(s for s in _validate(clean).scenarios if s.ground_truth.failure_mode == "link_flap")
    assert find_leaks(s, {"app.log": "%LINK-3-UPDOWN: link flapping on xe-0/0/1"}) == []


# --- fixtures -------------------------------------------------------------

def test_missing_fixture(bench):
    (bench / "fixtures" / "inc-100" / "metrics.csv").unlink()
    assert "metrics file missing: fixtures/inc-100/metrics.csv" in _problems(_validate(bench), "inc-100.yaml")


def test_path_outside_repo(bench):
    _edit_yaml(bench, "inc-100", telemetry={"metrics": "../outside.csv",
                                            "logs": "fixtures/inc-100/app.log"})
    assert any("points outside the repo" in p for p in _problems(_validate(bench), "inc-100.yaml"))


def test_fractional_counter(bench):
    csv_path = bench / "fixtures" / "inc-100" / "metrics.csv"
    lines = csv_path.read_text().splitlines()
    cols = lines[1].split(",")
    cols[4] = "1.5"  # if_in_discards
    lines[1] = ",".join(cols)
    csv_path.write_text("\n".join(lines) + "\n")
    assert any("counter if_in_discards='1.5'" in p for p in _problems(_validate(bench), "inc-100.yaml"))


def test_renamed_metric_column(bench):
    csv_path = bench / "fixtures" / "inc-100" / "metrics.csv"
    csv_path.write_text(csv_path.read_text().replace("rtt_p95_ms", "latency", 1))
    assert any("columns are" in p for p in _problems(_validate(bench), "inc-100.yaml"))


def test_log_timestamps_going_backwards(bench):
    _append_log(bench, "inc-100", "%NTP-6-SYNC: clock synchronised")  # 00:30 after 00:19: fine
    log = bench / "fixtures" / "inc-100" / "app.log"
    log.write_text(log.read_text() + "2026-01-01T00:00:00 %NTP-6-SYNC: clock synchronised\n")
    assert any("goes backwards" in p for p in _problems(_validate(bench), "inc-100.yaml"))


# --- the set as a whole ---------------------------------------------------

def test_copied_file_keeps_old_id(bench):
    shutil.copy(bench / "scenarios" / "inc-100.yaml", bench / "scenarios" / "inc-999.yaml")
    report = _validate(bench)
    assert "id 'inc-100' does not match filename 'inc-999.yaml'" in _problems(report, "inc-999.yaml")
    assert any("also used by inc-999.yaml" in p for p in _problems(report, "inc-100.yaml"))


def test_unused_fixture_folder_is_a_warning(bench):
    (bench / "fixtures" / "inc-777").mkdir()
    report = _validate(bench)
    assert report.ok
    assert "fixtures/inc-777/ is not used by any scenario" in report.warnings


def test_alarm_that_names_one_mode_is_a_warning(bench):
    s = next(s for s in _validate(bench).scenarios if s.ground_truth.failure_mode == "mtu_fragmentation")
    _edit_yaml(bench, s.id, seed_alarm="FRAG_ALERT on edge-rtr-1")
    report = _validate(bench)
    assert any("alarm 'FRAG_ALERT' always means 'mtu_fragmentation'" in w for w in report.warnings)


# --- the committed benchmark ----------------------------------------------

def test_repo_benchmark_passes_validation():
    report = _validate(REPO)
    assert report.ok, {p.name: e for p, e in report.errors.items() if e}
