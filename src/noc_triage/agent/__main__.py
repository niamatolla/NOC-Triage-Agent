"""CLI: run one incident end to end against the configured model server.

    python -m noc_triage.agent --scenario inc-100
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import get_settings, make_client
from ..schema import load_scenario
from .loop import run_incident

REPO = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser(description="Run one NOC incident through the triage agent.")
    ap.add_argument("--scenario", required=True, help="scenario id (inc-100) or path to a .yaml")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=10.0, help="per-tool timeout (s)")
    args = ap.parse_args()

    path = args.scenario if args.scenario.endswith(".yaml") \
        else str(REPO / "scenarios" / f"{args.scenario}.yaml")
    scn = load_scenario(path)

    s = get_settings()
    print(f"model endpoint: {s.base_url}  (model={s.model})")
    pad = run_incident(make_client(), scn, REPO, model=s.model,
                       max_steps=args.max_steps, tool_timeout=args.timeout)

    print("\n--- trajectory " + "-" * 40)
    for i, st in enumerate(pad.trace, 1):
        a = {k: (v[:40] + "…" if isinstance(v, str) and len(v) > 40 else v) for k, v in st.args.items()}
        print(f"{i:>2}. {st.tool:<20} {st.status:<9} {st.latency_ms:6.0f}ms  {a}")

    print("\n--- diagnosis + remediation " + "-" * 27)
    p = pad.proposal
    print(f"root cause   : {p['root_cause']}")
    print(f"action       : {p['action']}")
    print(f"justification: {p['justification']}")
    if "confirm_first" in p:
        print(f"CONFIRM FIRST: {p['confirm_first']}")
    if pad.decision:
        print(f"guardrail    : {pad.decision.reason}")

    print("\n--- metrics " + "-" * 44)
    print(f"steps used         : {pad.steps_used}")
    print(f"tool-call attempts : {pad.attempts}")
    print(f"malformed calls    : {pad.malformed}  (rate {pad.malformed_rate:.1%})")
    print(f"stop reason        : {pad.stop_reason}")
    if pad.error:
        raise SystemExit(f"model error: {pad.error}")


if __name__ == "__main__":
    main()