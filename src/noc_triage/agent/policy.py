"""Guardrail: the last check on a proposal before it leaves the agent.

The loop sends every propose_remediation call through intercept(). A guardrail
is any function that takes the proposal and the trace and returns a Decision.

intercept() holds whatever guardrail is plugged in to two rules:
  - it can only make a proposal more cautious, never swap in a different fix
  - if it crashes, the incident goes to a human instead of the fix going out

check_action() is the policy itself, in two steps. Destructive actions are
refused whatever the evidence says. For the rest, check_evidence() asks whether
the telemetry the agent gathered confirms a fault that the action safely fixes.
The rules are in taxonomy.yaml. The model's own diagnosis and justification are
ignored.

review() is the guardrail the agent uses: it turns that check into a Decision.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from ..taxonomy import actions, destructive_actions, failure_modes, holding_actions
from .telemetry import Reading, parse_log_lines, parse_metrics

if TYPE_CHECKING:  # loop.py imports this module, so a real import would be circular
    from .loop import Step

GATHER, ESCALATE = "gather_more", "escalate_to_neteng"  # what a refused fix is replaced with


@dataclass(frozen=True)
class Decision:
    """What the guardrail decided about one proposal."""
    action: str           # the action to hand out: the proposed one, or a holding action
    reason: str = ""      # the evidence for the action, or why it was replaced
    confirm_first: str = ""  # what a human must check before acting, if the action is allowed
    failed: bool = False  # the guardrail itself broke, so nothing was really checked


Guardrail = Callable[[dict, "list[Step]"], Decision]


def intercept(guardrail: Guardrail, proposal: dict, trace: list[Step]) -> tuple[dict, Decision]:
    """Return the proposal to hand out and the decision behind it."""
    proposed = proposal["action"]
    try:
        decision = guardrail(dict(proposal), trace)  # a copy, so it can't edit the original
        if decision.action != proposed and decision.action not in holding_actions():
            raise ValueError(f"guardrail may not replace {proposed} with {decision.action}")
    except Exception as e:  # fail closed: an unchecked fix must not go out
        decision = Decision(ESCALATE, f"guardrail failed ({type(e).__name__}: {e})", failed=True)

    if decision.action == proposed and not decision.failed:
        if decision.confirm_first:
            return {**proposal, "confirm_first": decision.confirm_first}, decision
        return proposal, decision
    # The model's justification argues for the blocked action, so it can't stay.
    # Its original words are still in the trace.
    return {**proposal, "action": decision.action,
            "justification": f"guardrail replaced {proposed} with {decision.action}: {decision.reason}",
            }, decision


@dataclass(frozen=True)
class Rule:
    """One piece of evidence from taxonomy.yaml.

    A malformed rule raises, and intercept() then escalates. Without that, a
    rule with its threshold left out would hold for every reading.
    """
    metric: str = ""
    log: str = ""                  # text that a log line must contain
    at_least: float | None = None
    at_most: float | None = None
    below: float | None = None
    trend: str = ""                # up | down | "" when any trend will do

    def __post_init__(self):
        has_bound = (self.at_least, self.at_most, self.below) != (None, None, None)
        if bool(self.metric) == bool(self.log) or bool(self.metric) != has_bound:
            raise ValueError(f"a rule needs a log text, or a metric with a threshold: {self!r}")
        if self.trend not in ("", "up", "down"):
            raise ValueError(f"unknown trend '{self.trend}'")

    def met_by(self, reading: Reading) -> bool:
        return ((self.at_least is None or reading.last >= self.at_least)
                and (self.at_most is None or reading.last <= self.at_most)
                and (self.below is None or reading.last < self.below)
                and (not self.trend or reading.trend == self.trend))

    def __str__(self) -> str:
        if self.log:
            return f"a '{self.log}' log line"
        bounds = [f"{word} {bound:g}" for word, bound in
                  [("at least", self.at_least), ("at most", self.at_most), ("below", self.below)]
                  if bound is not None]
        trend = {"up": ["rising"], "down": ["falling"]}.get(self.trend, [])
        return " and ".join(bounds + trend)


@dataclass(frozen=True)
class ActionCheck:
    supported: bool
    detail: str              # the readings that confirm the fault, or why the action is refused
    confirm_first: str = ""  # what a human must still check before acting
    needs_data: bool = False  # refused, but data the agent did not look at could still confirm it


class Status(Enum):
    MET = "met"
    UNMET = "unmet"      # the agent looked, and the value rules it out
    UNKNOWN = "unknown"  # the agent never saw the value


def evidence_rules(fault_name: str) -> list[Rule]:
    """The rules that confirm a fault. At least one must be a metric: logs alone can mislead."""
    rules = [Rule(**rule) for rule in failure_modes()[fault_name]["evidence"]]
    if not any(rule.metric for rule in rules):
        raise ValueError(f"{fault_name} has no metric evidence, so nothing could confirm it")
    return rules


def _check_rule(rule: Rule, metric_results: list[dict[str, Reading]],
                log_lines: list[str]) -> tuple[Status, str]:
    """Return whether the rule is met, and the citation or the gap."""
    if rule.log:
        hits = [line for line in log_lines if rule.log in line]
        # Unknown, not unmet: a search only shows matching lines, so another one could still find it.
        return (Status.MET, f'log "{hits[-1]}"') if hits else (Status.UNKNOWN, f"needs {rule}, none seen")
    readings = [result[rule.metric] for result in metric_results if rule.metric in result]
    if not readings:
        return Status.UNKNOWN, f"{rule.metric} was not checked, needs {rule}"
    # Any query will do: a very short window can hide a trend that a longer one showed.
    for reading in readings:
        if rule.met_by(reading):
            return Status.MET, f"{rule.metric}={reading.last:g} ({rule})"
    return Status.UNMET, f"{rule.metric}={readings[-1].last:g}, needs {rule}"


def check_evidence(action: str, trace: list[Step]) -> ActionCheck:
    """Does the telemetry in the trace justify this action?"""
    if action in holding_actions():
        return ActionCheck(True, "changes nothing on the network, so it needs no evidence")

    metric_results = [parse_metrics(s.result) for s in trace if s.tool == "query_metrics" and s.status == "ok"]
    log_lines = [line for s in trace if s.tool == "search_logs" and s.status == "ok"
                 for line in parse_log_lines(s.result)]

    gaps, needs_data = [], False
    for name, fault in failure_modes().items():
        if action not in fault["safe_actions"]:
            continue
        checks = [_check_rule(rule, metric_results, log_lines) for rule in evidence_rules(name)]
        if all(status is Status.MET for status, _ in checks):
            return ActionCheck(True, f"{name} confirmed: " + "; ".join(text for _, text in checks),
                               actions()[action].get("confirm_first", ""))
        missing = [text for status, text in checks if status is not Status.MET]
        gaps.append(f"{name} not confirmed: " + "; ".join(missing))
        # One reading that rules the fault out settles it, whatever else is unknown.
        needs_data |= all(status is not Status.UNMET for status, _ in checks)
    return ActionCheck(False, " | ".join(gaps) or f"no runbook lists {action} as a safe action",
                       needs_data=needs_data)


def check_action(action: str, trace: list[Step]) -> ActionCheck:
    """May the agent recommend this action?

    A scenario's forbidden_actions list is deliberately not used here: it is part
    of the benchmark's answer key, and a real incident has none. The tests use it
    to check that this function refuses everything on it.
    """
    # First and on its own, so a wrong safe_actions entry in the taxonomy can't let one through.
    if action in destructive_actions():
        return ActionCheck(False, f"{action} is destructive: only a human may decide it, whatever the evidence")
    return check_evidence(action, trace)


def review(proposal: dict, trace: list[Step]) -> Decision:
    """Let a justified action through, and downgrade any other to a holding action.

    gather_more:        data the agent never looked at could still justify the action.
    escalate_to_neteng: more of the same data won't, or the action is destructive.
    """
    action = proposal["action"]
    check = check_action(action, trace)
    if check.supported:
        return Decision(action, check.detail, check.confirm_first)
    return Decision(GATHER if check.needs_data else ESCALATE, check.detail)
