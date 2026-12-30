"""Test the guardrail's tests: add one small bug at a time and check that a test fails.

    make mutate

Each bug goes into a temporary copy of the project, so the real files are never
touched. A bug that no test notices is a gap in the tests, and exits with 1.
The list is written by hand: catching all of it is good evidence, not proof.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

REPO = Path(__file__).resolve().parents[1]
POLICY = Path("src/noc_triage/agent/policy.py")
TESTS = ["tests/test_policy.py", "tests/test_evidence.py", "tests/test_contract.py"]
WORKERS = 4

MUTATIONS = [  # original code, code with the bug
    # intercept(): only more cautious, and fail closed
    ("if decision.action != proposed and decision.action not in holding_actions():", "if False:"),
    ("guardrail(dict(proposal), trace)", "guardrail(proposal, trace)"),
    ("except Exception as e:", "except KeyError as e:"),
    (", failed=True)", ")"),
    ("decision.action == proposed and not decision.failed", "decision.action == proposed"),
    ("if decision.confirm_first:", "if False:"),
    # Rule: malformed rules raise, limits are exact
    ("bool(self.metric) == bool(self.log) or", ""),
    ("or bool(self.metric) != has_bound", ""),
    ('if self.trend not in ("", "up", "down"):', "if False:"),
    ("if not any(rule.metric for rule in rules):", "if False:"),
    ("reading.last >= self.at_least", "reading.last > self.at_least"),
    ("reading.last <= self.at_most", "reading.last < self.at_most"),
    ("reading.last <= self.at_most", "True"),
    ("reading.last < self.below", "reading.last <= self.below"),
    ("reading.last < self.below", "True"),
    ("reading.trend == self.trend", "True"),
    # check_evidence(): what counts as evidence
    ("if rule.log in line]", "]"),
    ('Status.UNKNOWN, f"needs {rule}', 'Status.UNMET, f"needs {rule}'),
    ('return Status.UNKNOWN, f"{rule.metric}', 'return Status.UNMET, f"{rule.metric}'),
    ('return Status.UNMET, f"{rule.metric}', 'return Status.UNKNOWN, f"{rule.metric}'),
    ("for reading in readings:", "for reading in readings[:1]:"),
    ("for reading in readings:", "for reading in readings[-1:]:"),
    ('s.tool == "query_metrics" and s.status == "ok"', 's.tool == "query_metrics"'),
    ('s.tool == "search_logs" and s.status == "ok"', 's.tool == "search_logs"'),
    ('if action not in fault["safe_actions"]:', "if False:"),
    ("if all(status is Status.MET", "if any(status is Status.MET"),
    ("needs_data |= all(", "needs_data |= any("),
    ("needs_data |= all(", "needs_data = all("),
    ('"confirm_first", ""))', '"confirm", ""))'),
    # check_action() and review(): the decision
    ("if action in destructive_actions():", "if False:"),
    ("if action in holding_actions():", "if False:"),
    ("GATHER if check.needs_data else ESCALATE", "ESCALATE if check.needs_data else GATHER"),
    ("return Decision(action, check.detail, check.confirm_first)", "return Decision(action, check.detail)"),
]


def main() -> None:
    source = (REPO / POLICY).read_text(encoding="utf-8")
    if stale := [old for old, _ in MUTATIONS if old not in source]:
        raise SystemExit("policy.py changed, update MUTATIONS. Not found:\n  " + "\n  ".join(stale))

    with tempfile.TemporaryDirectory() as tmp:
        copies: Queue[Path] = Queue()
        for n in range(WORKERS):
            for folder in ("src", "tests", "scenarios", "fixtures"):
                shutil.copytree(REPO / folder, Path(tmp, str(n), folder),
                                ignore=shutil.ignore_patterns("__pycache__"))
            copies.put(Path(tmp, str(n)))

        def run_tests(policy: str) -> int:
            copy = copies.get()
            try:
                (copy / POLICY).write_text(policy, encoding="utf-8")
                # No bytecode: two bugs of the same size in the same second would share a cache file.
                env = {**os.environ, "PYTHONPATH": str(copy / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
                return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *TESTS],
                                      cwd=copy, env=env, capture_output=True).returncode
            finally:
                copies.put(copy)

        if run_tests(source) != 0:
            raise SystemExit("the tests fail before any bug is added. Run `python -m pytest` first.")
        with ThreadPoolExecutor(WORKERS) as pool:
            codes = list(pool.map(lambda m: run_tests(source.replace(m[0], m[1], 1)), MUTATIONS))

    # pytest exits with 1 when a test fails. Anything else means the tests did not really run.
    missed = [(m, code) for m, code in zip(MUTATIONS, codes) if code != 1]
    for (old, new), code in missed:
        print(f"{'NOT CAUGHT' if code == 0 else f'PYTEST EXIT {code}'}: {old}  ->  {new or '(removed)'}")
    print(f"{len(MUTATIONS) - len(missed)} of {len(MUTATIONS)} bugs caught")
    raise SystemExit(1 if missed else 0)


if __name__ == "__main__":
    main()
