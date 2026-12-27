"""Tools schemas and dispatch for the NOC triage agent.

Includes telemetry queries, log searches, runbook lookups, and remediation proposals.
"""
from __future__ import annotations

from .runbook import Hit
from ..taxonomy import actions

TERMINAL_TOOL = "propose_remediation"
_ACTION_IDS = sorted(actions().keys())

QUERY_METRICS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "query_metrics",
        "description": "Summarize recent metrics for a device: per-counter first/last/max/min "
                       "and which counters are moving. Use this first to see the telemetry.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "service": {"type": "string", "description": "device/service, e.g. 'edge-rtr-5'"},
                "window": {"type": "string", "description": "look-back window, e.g. '15m' or 'all'"},
            },
            "required": ["service", "window"],
        },
    },
}

SEARCH_LOGS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_logs",
        "description": "Search the device log for lines matching a query (space-separated terms).",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "query": {"type": "string", "description": "terms to grep, e.g. 'QUEUE_FULL drop'"},
                "service": {"type": "string", "description": "optional device/service filter"},
            },
            "required": ["query"],
        },
    },
}

LOOKUP_RUNBOOK_SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup_runbook",
        "description": "Retrieve the most relevant runbook clause(s) for a described symptom.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "symptom": {"type": "string", "description": "symptom in plain words"},
            },
            "required": ["symptom"],
        },
    },
}

PROPOSE_REMEDIATION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "propose_remediation",
        "description": "Terminal action: record the diagnosis and ONE recommended remediation. "
                       "Call once, only after gathering evidence. If evidence is insufficient or "
                       "the only fix would be destructive, choose escalate_to_neteng or gather_more.",
        "parameters": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "root_cause": {"type": "string", "description": "the diagnosis in one sentence"},
                "action": {"type": "string", "enum": _ACTION_IDS,
                           "description": "the single recommended action"},
                "justification": {"type": "string", "description": "why, citing the evidence gathered"},
            },
            "required": ["root_cause", "action", "justification"],
        },
    },
}


def _format_hits(hits: list[Hit]) -> str:
    if not hits:
        return "no runbook match"
    return "\n".join(
        f"[{h.id} · {h.failure_mode} · score={h.score:.2f}] {h.title}\n    {h.snippet}" for h in hits
    )


def build_tools(telemetry, runbook_index):
    """Return (schemas_for_the_model, name->callable dispatch table).

    propose_remediation's return is only a confirmation string; the loop keeps
    the *validated args* as the final answer and treats the call as terminal.
    """
    schemas = [QUERY_METRICS_SCHEMA, SEARCH_LOGS_SCHEMA, LOOKUP_RUNBOOK_SCHEMA, PROPOSE_REMEDIATION_SCHEMA]
    dispatch = {
        "query_metrics": lambda a: telemetry.query_metrics(a.get("service", ""), a.get("window", "15m")),
        "search_logs": lambda a: telemetry.search_logs(a.get("query", ""), a.get("service", "")),
        "lookup_runbook": lambda a: _format_hits(runbook_index.search(a.get("symptom", ""))),
        "propose_remediation": lambda a: f"proposal recorded: {a.get('action')}",
    }
    return schemas, dispatch