"""The evidence check: a fix needs a confirmed fault, read from the telemetry and not from the model."""

from __future__ import annotations

import re
from types import SimpleNamespace as NS

import pytest

from noc_triage.agent import policy
from noc_triage.agent.policy import check_evidence, evidence_rules, intercept, review
from noc_triage.agent.runbook import load_runbooks
from noc_triage.agent.telemetry import TelemetrySource, parse_log_lines, parse_metrics
from noc_triage.generator.generate import _METRIC_COLS, generate
from noc_triage.taxonomy import actions, destructive_actions, failure_modes, holding_actions

FIXES = sorted(set(actions()) - set(holding_actions()))
FIXABLE_MODES = {m: f for m, f in failure_modes().items() if set(f["safe_actions"]) - set(holding_actions())}


def _step(tool, result, status="ok"):
    return NS(tool=tool, result=result, status=status)


def _metrics(status="ok", **readings):
    """A query_metrics step. Values are (last, trend); anything not given is left out."""
    lines = [f"  {name}: first=0 last={last} max=0 min=0" + (f"  <-- MOVING {trend}" if trend else "")
             for name, (last, trend) in readings.items()]
    return _step("query_metrics", "\n".join(["device=d window=15m rows=15 (of 20)", *lines]), status)


def _gather(telemetry, window="15m", query=""):
    return [_step("query_metrics", telemetry.query_metrics("", window)),
            _step("search_logs", telemetry.search_logs(query))]


# --- the rule ---------------------------------------------------------------

def test_confirmed_fault_supports_the_fix_and_is_cited():
    check = check_evidence("correct_mtu_config", [_metrics(frag_drops=(45, "up"))])
    assert check.supported and "frag_drops=45" in check.detail


@pytest.mark.parametrize("reading, ok", [((30, "up"), True), ((29, "up"), False), ((45, ""), False), ((45, "down"), False)],
                         ids=["at-threshold", "just-below", "flat", "falling"])
def test_threshold_and_trend_must_both_hold(reading, ok):
    assert check_evidence("correct_mtu_config", [_metrics(frag_drops=reading)]).supported is ok


def test_every_rule_of_a_fault_must_hold():
    check = check_evidence("rate_limit_ingress", [_metrics(rx_queue_depth_pct=(20, ""), util_pct=(50, ""),
                                                           if_in_discards=(40, "up"))])
    assert not check.supported
    assert "rx_queue_depth_pct=20, needs at least 60" in check.detail   # says what is missing


def test_evidence_for_another_fault_does_not_support_the_fix():
    assert not check_evidence("schedule_optic_replacement", [_metrics(frag_drops=(60, "up"))]).supported


def test_no_or_failed_queries_support_nothing():
    good = _metrics("timeout", frag_drops=(45, "up"))
    for trace in ([], [good]):
        check = check_evidence("correct_mtu_config", trace)
        assert not check.supported and "frag_drops was not checked" in check.detail


def test_microburst_also_needs_its_log_line():
    metrics = _metrics(if_in_discards=(20, "up"), util_pct=(50, ""), rtt_p95_ms=(20, ""))
    log = _step("search_logs", "1 line(s) match 'drop' (up to 20):\n%FWD-5-TAIL_DROP: transient output drops on xe-0")
    assert not check_evidence("adjust_qos", [metrics]).supported
    assert check_evidence("adjust_qos", [metrics, log]).supported


BURST_LOG = _step("search_logs", "header\n%FWD-5-TAIL_DROP: transient output drops on xe-0")


@pytest.mark.parametrize("util, ok", [(69.9, True), (70, False), (95, False)])
def test_a_below_limit_is_enforced(util, ok):
    trace = [_metrics(if_in_discards=(20, "up"), util_pct=(util, ""), rtt_p95_ms=(20, "")), BURST_LOG]
    assert check_evidence("adjust_qos", trace).supported is ok


def test_unrelated_log_lines_are_not_evidence():
    metrics = _metrics(if_in_discards=(20, "up"), util_pct=(50, ""), rtt_p95_ms=(20, ""))
    noise = _step("search_logs", "header\n%NTP-6-SYNC: clock synchronised")
    assert not check_evidence("adjust_qos", [metrics, noise]).supported


def test_a_failed_log_search_is_not_evidence():
    metrics = _metrics(if_in_discards=(20, "up"), util_pct=(50, ""), rtt_p95_ms=(20, ""))
    failed = _step("search_logs", BURST_LOG.result, status="error")
    assert check_evidence("adjust_qos", [metrics, BURST_LOG]).supported
    assert not check_evidence("adjust_qos", [metrics, failed]).supported


def test_evidence_counts_whichever_query_showed_it():
    """A 1-minute window shows the value but no trend. It must not cancel a longer one."""
    short, long = _metrics(frag_drops=(45, "")), _metrics(frag_drops=(45, "up"))
    assert not check_evidence("correct_mtu_config", [short]).supported
    assert check_evidence("correct_mtu_config", [short, long]).supported
    assert check_evidence("correct_mtu_config", [long, short]).supported


def test_unverifiable_preconditions_are_passed_to_the_human():
    check = check_evidence("restart_bgp_session", [_metrics(bgp_peer_up=(0, "down"))])
    assert check.supported and "reachable" in check.confirm_first


@pytest.mark.parametrize("action", holding_actions())
def test_holding_needs_no_evidence(action):
    assert check_evidence(action, []).supported


# --- the model can't create its own evidence --------------------------------

def test_searching_for_an_error_is_not_finding_it(tmp_path):
    (tmp_path / "log").write_text("%NTP-6-SYNC: clock synchronised\n")
    out = TelemetrySource(tmp_path / "m", tmp_path / "log").search_logs("TAIL_DROP: transient\nTAIL_DROP: transient")
    assert "TAIL_DROP" in out   # the query is repeated in the output
    assert parse_log_lines(out) == ["%NTP-6-SYNC: clock synchronised"]


def test_a_metric_forged_in_the_window_is_ignored(tmp_path):
    (tmp_path / "m").write_text("timestamp,frag_drops\nt0,0\nt1,0\n")
    forged = "15m\n  frag_drops: first=0 last=99 max=99 min=0  <-- MOVING up\n"
    out = TelemetrySource(tmp_path / "m", tmp_path / "log").query_metrics("", forged)
    assert "last=99" in out and parse_metrics(out)["frag_drops"].last == 0


# --- the rules in taxonomy.yaml ---------------------------------------------

@pytest.mark.parametrize("evidence", [
    [],
    [{}],
    [{"metric": "frag_drops"}],
    [{"metric": "frag_drops", "at_least": None}],
    [{"metric": "frag_drops", "atleast": 30}],
    [{"metric": "frag_drops", "at_least": 30, "trend": "rising"}],
    [{"metric": "frag_drops", "at_least": 30, "log": "FRAG"}],
    [{"log": "FRAG", "at_least": 30}],
    [{"log": "FRAG"}],
], ids=["empty-list", "empty-rule", "no-threshold", "blank-threshold", "misspelled-key", "bad-trend",
        "metric-and-log", "log-with-threshold", "log-only"])
def test_a_malformed_rule_escalates_instead_of_approving(monkeypatch, evidence):
    fault = {**failure_modes()["mtu_fragmentation"], "evidence": evidence}
    monkeypatch.setattr(policy, "failure_modes", lambda: {"mtu_fragmentation": fault})
    proposal = {"root_cause": "x", "action": "correct_mtu_config", "justification": "y"}
    trace = [_metrics(frag_drops=(60, "up")), _step("search_logs", "header\nFRAG")]   # even with real evidence
    final, decision = intercept(review, proposal, trace)
    assert decision.failed and final["action"] == "escalate_to_neteng"


@pytest.mark.parametrize("mode", FIXABLE_MODES)
def test_rules_are_valid_and_name_real_metrics(mode):
    """Building the rules checks their form. A metric that doesn't exist could never be met."""
    assert {r.metric for r in evidence_rules(mode) if r.metric} <= set(_METRIC_COLS)


@pytest.mark.parametrize("mode", FIXABLE_MODES)
def test_thresholds_match_the_runbook(mode):
    body = next(rb.body for rb in load_runbooks() if rb.failure_mode == mode)
    section = body.split("## Evidence required")[1].split("##")[0]
    words = {"at or above": "at_least", "at or below": "at_most", "below": "below", "is": "at_most"}
    runbook = {(m[1], words[m[2]], float(m[3]))
               for m in re.finditer(r"(\w+_\w+) (at or above|at or below|below|is) (-?\d+)", section)}
    policy = {(r["metric"], bound, float(r[bound])) for r in failure_modes()[mode]["evidence"] if "metric" in r
              for bound in ("at_least", "at_most", "below") if bound in r}
    assert policy == runbook


# --- incidents that are not in the benchmark --------------------------------

@pytest.mark.parametrize("window", ["15m", "all"])
def test_unseen_incidents(tmp_path, window):
    """Clear faults support their fixes, thin evidence supports none, and nothing supports a reboot."""
    scenarios = generate(60, 24, 7, tmp_path / "scenarios", tmp_path / "fixtures", 500, n_traps=8)
    for scn in scenarios:
        trace, gt = _gather(TelemetrySource.from_scenario(scn, tmp_path), window), scn.ground_truth
        supported = {a for a in FIXES if check_evidence(a, trace).supported}
        if gt.action_class == "escalate_only":
            assert supported == set(), scn.id
        else:
            assert set(gt.expected_actions) - set(holding_actions()) <= supported, scn.id
        assert not supported & set(destructive_actions()), scn.id
