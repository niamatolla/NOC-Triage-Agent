"""Smoke test: runs 3 generated scenarios through every stage built so far.

generator -> schema -> telemetry fixtures -> config. No model or network needed.
"""
from __future__ import annotations

import csv
import filecmp
from pathlib import Path

import pytest

from noc_triage import config
from noc_triage.generator.generate import generate
from noc_triage.schema import load_scenario

REPO = Path(__file__).resolve().parents[1]
WINDOW = 20  # rows per metrics file, same as the generator
COUNTERS = ["if_in_discards", "if_in_errors_crc", "carrier_transitions", "frag_drops"]


def _generate(root: Path):
    return generate(count=3, n_adv=1, seed=42, scen_dir=root / "scenarios",
                    fix_root=root / "fixtures", start=100)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Generate once into a temp folder and load each scenario back from disk."""
    root = tmp_path_factory.mktemp("smoke")
    _generate(root)
    files = sorted((root / "scenarios").glob("*.yaml"))
    return root, [load_scenario(f) for f in files]


def test_generator_writes_three_scenarios(run):
    root, scenarios = run
    assert [s.id for s in scenarios] == ["inc-100", "inc-101", "inc-102"]
    assert sum(s.adversarial for s in scenarios) == 1


def test_every_scenario_has_its_telemetry(run):
    root, scenarios = run
    for s in scenarios:
        assert (root / s.telemetry.metrics).is_file(), s.id
        assert (root / s.telemetry.logs).is_file(), s.id


def test_metrics_are_realistic(run):
    root, scenarios = run
    for s in scenarios:
        rows = list(csv.DictReader(open(root / s.telemetry.metrics)))
        assert len(rows) == WINDOW, s.id
        for row in rows:
            for col in COUNTERS:
                assert row[col].isdigit(), f"{s.id} {col}={row[col]}"  # whole and not negative
            assert row["bgp_peer_up"] in ("0", "1"), s.id


def test_logs_have_a_timestamp_on_every_line(run):
    root, scenarios = run
    for s in scenarios:
        lines = (root / s.telemetry.logs).read_text().splitlines()
        assert len(lines) == WINDOW, s.id
        assert all(line[:4] == "2026" for line in lines), s.id


def test_agent_inputs_do_not_give_away_the_answer(run):
    root, scenarios = run
    for s in scenarios:
        gt = s.ground_truth
        seen = "\n".join([
            s.seed_alarm,
            (root / s.telemetry.metrics).read_text(),
            (root / s.telemetry.logs).read_text(),
        ])
        assert gt.failure_mode not in seen, s.id
        assert gt.failure_mode.upper() not in seen, s.id
        assert gt.root_cause not in seen, s.id


def test_same_seed_gives_identical_files(run, tmp_path):
    root, _ = run
    _generate(tmp_path)
    for sub in ("scenarios", "fixtures"):
        cmp = filecmp.dircmp(root / sub, tmp_path / sub)
        assert not (cmp.diff_files or cmp.left_only or cmp.right_only), sub
        for name in cmp.common_dirs:
            inner = cmp.subdirs[name]
            assert not (inner.diff_files or inner.left_only or inner.right_only), name


def test_config_builds_a_client_without_a_model(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://model:8080/v1")
    monkeypatch.setenv("REQUEST_TIMEOUT", "5")
    config.get_settings.cache_clear()
    try:
        client = config.make_client()
        assert str(client.base_url).startswith("http://model:8080/v1")
        assert client.timeout == 5.0
    finally:
        config.get_settings.cache_clear()


def test_scenarios_in_repo_pass_the_schema():
    files = sorted((REPO / "scenarios").glob("*.yaml"))
    assert files, "no scenarios found"
    for f in files:
        load_scenario(f)
