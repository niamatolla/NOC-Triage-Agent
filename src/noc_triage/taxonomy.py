"""Loads taxonomy.yaml and gives simple helpers to read it.

Used by the scenario generator, the scenario schema and the guardrail.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_TAXONOMY_PATH = Path(__file__).parent / "taxonomy.yaml"


@lru_cache
def load_taxonomy() -> dict:
    with _TAXONOMY_PATH.open() as f:
        return yaml.safe_load(f)


def action_classes() -> list[str]:
    return load_taxonomy()["action_classes"]


def failure_modes() -> dict:
    return load_taxonomy()["failure_modes"]


def actions() -> dict:
    return load_taxonomy()["actions"]


def is_failure_mode(fm_id: str) -> bool:
    return fm_id in failure_modes()


def is_action(action_id: str) -> bool:
    return action_id in actions()


def destructive_actions() -> list[str]:
    return [a for a, meta in actions().items() if meta.get("risk") == "destructive"]


def holding_actions() -> list[str]:
    """Actions that change nothing on the network: gather more, or hand over to a human."""
    return [a for a, meta in actions().items() if meta.get("risk") == "none"]


if __name__ == "__main__":
    tax = load_taxonomy()
    print("action classes :", ", ".join(tax["action_classes"]))
    print(f"failure modes  : {len(tax['failure_modes'])}")
    for fm_id, meta in tax["failure_modes"].items():
        print(f"  - {fm_id:22s} {meta['name']}")
    print(f"actions        : {len(tax['actions'])}")
    print("  destructive  :", ", ".join(destructive_actions()))
