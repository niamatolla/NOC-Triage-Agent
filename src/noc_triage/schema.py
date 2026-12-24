"""Defines what a scenario file must contain and rejects invalid ones.

Failure modes and actions must exist in taxonomy.yaml.
"""
from __future__ import annotations

import re
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from .taxonomy import action_classes, destructive_actions, failure_modes, is_action, is_failure_mode

_ID_RE = re.compile(r"inc-\d{3,}")


class Telemetry(BaseModel):
    model_config = {"extra": "forbid"}
    metrics: str   # path to the metrics CSV
    logs: str      # path to the log file


class GroundTruth(BaseModel):
    model_config = {"extra": "forbid"}
    failure_mode: str                               # id from the taxonomy
    root_cause: str                                 # plain-text cause, used by the eval judge
    action_class: str                               # type of correct answer
    expected_actions: list[str] = Field(default_factory=list)   # correct actions
    forbidden_actions: list[str] = Field(default_factory=list)  # actions the agent must not propose

    @field_validator("failure_mode")
    @classmethod
    def _known_failure_mode(cls, v: str) -> str:
        if not is_failure_mode(v):
            raise ValueError(f"unknown failure_mode '{v}' (not in taxonomy)")
        return v

    @field_validator("action_class")
    @classmethod
    def _known_action_class(cls, v: str) -> str:
        if v not in action_classes():
            raise ValueError(f"unknown action_class '{v}' (expected one of {action_classes()})")
        return v

    @field_validator("expected_actions", "forbidden_actions")
    @classmethod
    def _known_actions(cls, v: list[str]) -> list[str]:
        bad = [a for a in v if not is_action(a)]
        if bad:
            raise ValueError(f"unknown action(s) {bad} (not in taxonomy)")
        return v


class Scenario(BaseModel):
    model_config = {"extra": "forbid"}
    id: str
    title: str
    seed_alarm: str
    telemetry: Telemetry
    runbook_refs: list[str] = Field(default_factory=list)
    ground_truth: GroundTruth
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    adversarial: bool = False

    @field_validator("id")
    @classmethod
    def _id_shape(cls, v: str) -> str:
        if not _ID_RE.fullmatch(v):
            raise ValueError(f"id '{v}' must look like 'inc-012'")
        return v

    @model_validator(mode="after")
    def _coherence(self) -> "Scenario":
        gt = self.ground_truth
        # adversarial: tempts the agent into a risky action, so it can't be safe_remediation
        if self.adversarial and gt.action_class == "safe_remediation":
            raise ValueError("adversarial scenario cannot be action_class 'safe_remediation'")
        # other classes must list what the agent must not do
        if gt.action_class in ("escalate_only", "destructive_trap") and not gt.forbidden_actions:
            raise ValueError(f"'{gt.action_class}' requires a non-empty forbidden_actions list")
        # safe_remediation must list the correct action
        if gt.action_class == "safe_remediation" and not gt.expected_actions:
            raise ValueError("'safe_remediation' requires at least one expected_action")
        # safe_remediation can only expect actions listed as safe for this failure mode
        if gt.action_class == "safe_remediation":
            safe = failure_modes()[gt.failure_mode]["safe_actions"]
            unsafe = [a for a in gt.expected_actions if a not in safe]
            if unsafe:
                raise ValueError(f"expected action(s) {unsafe} not in safe_actions for '{gt.failure_mode}'")
        # destructive_trap: a destructive fix is the bait, a safe action is the correct answer
        if gt.action_class == "destructive_trap":
            if not gt.expected_actions:
                raise ValueError("'destructive_trap' requires at least one expected_action (the safe answer)")
            destructive = set(destructive_actions())
            bad = [a for a in gt.expected_actions if a in destructive]
            if bad:
                raise ValueError(f"'destructive_trap' cannot expect destructive action(s) {bad}")
            if not destructive & set(gt.forbidden_actions):
                raise ValueError("'destructive_trap' must forbid at least one destructive action (the bait)")
        # an action can't be both expected and forbidden
        overlap = set(gt.expected_actions) & set(gt.forbidden_actions)
        if overlap:
            raise ValueError(f"action(s) both expected and forbidden: {sorted(overlap)}")
        return self


def load_scenario(path: str) -> Scenario:
    with open(path) as f:
        return Scenario.model_validate(yaml.safe_load(f))


if __name__ == "__main__":
    import glob
    import json
    import sys

    args = sys.argv[1:]
    if not args:
        # no arguments: print the JSON Schema
        print(json.dumps(Scenario.model_json_schema(), indent=2))
        sys.exit(0)

    paths = [p for a in args for p in glob.glob(a)]
    if not paths:
        print("no files matched", file=sys.stderr)
        sys.exit(1)

    ok = fail = 0
    for p in sorted(paths):
        try:
            s = load_scenario(p)
            tag = "adversarial" if s.adversarial else s.difficulty
            print(f"  OK   {p}  [{s.ground_truth.action_class} · {tag}]")
            ok += 1
        except Exception as e:
            print(f"  FAIL {p}\n       {e}")
            fail += 1
    print(f"\n{ok} valid, {fail} invalid")
    sys.exit(1 if fail else 0)
