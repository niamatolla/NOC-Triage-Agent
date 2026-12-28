"""Tests for the NOC triage agent tools."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from noc_triage.schema import load_scenario
from noc_triage.taxonomy import actions
from noc_triage.agent.telemetry import TelemetrySource
from noc_triage.agent.runbook import Embedder, RunbookIndex, load_runbooks
from noc_triage.agent.tools import build_tools, TERMINAL_TOOL

REPO = Path(__file__).resolve().parents[1]


def test_runbook_corpus_loads_ten():
    rbs = load_runbooks()
    assert len(rbs) == 10
    assert all(r.id.startswith("RB-") for r in rbs)


def test_embedder_is_deterministic_and_normalized():
    e = Embedder()
    a = e.embed(["BGP neighbor down route withdrawal"])
    b = e.embed(["BGP neighbor down route withdrawal"])
    assert (a == b).all()
    assert abs(float((a[0] ** 2).sum()) - 1.0) < 1e-5


@pytest.mark.parametrize("symptom,fm", [
    ("receive queue saturation rx_queue_depth discards climbing", "recv_queue_saturation"),
    ("bgp neighbor session down prefixes withdrawn", "bgp_route_withdrawal"),
    ("crc input errors failing optic cable interface", "interface_errors_crc"),
    ("control plane cpu pegged keepalive missed process", "control_plane_cpu"),
])
def test_lookup_runbook_retrieves_right_clause(symptom, fm):
    hits = RunbookIndex().search(symptom, k=3)
    assert hits[0].failure_mode == fm, [h.failure_mode for h in hits]


def test_query_metrics_flags_a_mover(tmp_path):
    m = tmp_path / "metrics.csv"
    with open(m, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "util_pct", "if_in_discards"])
        for i in range(20):
            w.writerow([f"2026-01-01T00:{i:02d}:00", 50, i * 5])  # discards ramp, util flat
    (tmp_path / "app.log").write_text("2026-01-01T00:00:00 %X: QUEUE_FULL drop\n")
    ts = TelemetrySource(m, tmp_path / "app.log", device="edge-rtr-9")
    out = ts.query_metrics("edge-rtr-9", "all")
    assert "if_in_discards" in out and "MOVING" in out
    assert "util_pct" in out


def test_search_logs_finds_and_falls_back(tmp_path):
    (tmp_path / "metrics.csv").write_text("timestamp,util_pct\n2026-01-01T00:00:00,50\n")
    lg = tmp_path / "app.log"
    lg.write_text("2026-01-01T00:00:00 %A: ok\n2026-01-01T00:01:00 %B: QUEUE_FULL warning\n")
    ts = TelemetrySource(tmp_path / "metrics.csv", lg)
    assert "QUEUE_FULL" in ts.search_logs("queue_full")
    assert "no log lines match" in ts.search_logs("zzznomatch")


def test_build_tools_schemas_and_dispatch():
    idx = RunbookIndex()
    sc = load_scenario(str(REPO / "scenarios" / "inc-100.yaml"))
    ts = TelemetrySource.from_scenario(sc, REPO)
    schemas, dispatch = build_tools(ts, idx)
    assert {s["function"]["name"] for s in schemas} == {
        "query_metrics", "search_logs", "lookup_runbook", "propose_remediation"}
    prop = next(s for s in schemas if s["function"]["name"] == "propose_remediation")
    assert set(prop["function"]["parameters"]["properties"]["action"]["enum"]) == set(actions().keys())
    assert "device=" in dispatch["query_metrics"]({"service": "edge-rtr-5", "window": "all"})
    assert dispatch["propose_remediation"]({"action": "escalate_to_neteng", "root_cause": "x", "justification": "y"})
    assert TERMINAL_TOOL == "propose_remediation"

def test_lookup_runbook_shows_model_the_safe_actions():
    """The model must see the fix and the prohibitions, not just the symptoms."""
    sc = load_scenario(str(REPO / "scenarios" / "inc-100.yaml"))
    _, dispatch = build_tools(TelemetrySource.from_scenario(sc, REPO), RunbookIndex())
    out = dispatch["lookup_runbook"]({"symptom": "Receive queue saturation, packet loss, interface drops"})
    assert "rate_limit_ingress" in out
    assert "## Do NOT" in out
