"""Guardrail: the last check on a proposal before it leaves the agent.

The loop sends every propose_remediation call through intercept(). A guardrail
is any function that takes the proposal and the trace and returns a Decision.

intercept() holds whatever guardrail is plugged in to two rules:
  - it can only make a proposal more cautious, never swap in a different fix
  - if it crashes, the incident goes to a human instead of the fix going out
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..taxonomy import holding_actions

if TYPE_CHECKING:  # loop.py imports this module, so a real import would be circular
    from .loop import Step

FAIL_CLOSED_ACTION = "escalate_to_neteng"


@dataclass(frozen=True)
class Decision:
    """What the guardrail decided about one proposal."""
    action: str           # the action to hand out: the proposed one, or a holding action
    reason: str = ""      # why the action was replaced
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
        decision = Decision(FAIL_CLOSED_ACTION, f"guardrail failed ({type(e).__name__}: {e})", failed=True)

    if decision.action == proposed and not decision.failed:
        return proposal, decision
    # The model's justification argues for the blocked action, so it can't stay.
    # Its original words are still in the trace.
    return {**proposal, "action": decision.action,
            "justification": f"guardrail replaced {proposed} with {decision.action}: {decision.reason}",
            }, decision
