"""HTTP API around the triage loop. This is what the agent container serves.

    GET  /health                    is the service up (says nothing about the model)
    GET  /incidents                 the incidents it can triage, with their alarms
    POST /incidents/{id}/triage     investigate one and return the recommendation

It only recommends. Nothing here runs a fix.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel

from ..config import get_settings, make_client
from ..schema import Scenario, load_scenario
from .loop import run_incident
from .runbook import RunbookIndex

REPO = Path(__file__).resolve().parents[3]

app = FastAPI(title="NOC Triage Agent")


class Incident(BaseModel):
    """What an operator would see. Never the ground truth or the title, which name the answer."""
    id: str
    alarm: str


class Triage(BaseModel):
    incident_id: str
    # proposed: the agent finished. Anything else: it gave up, and the action is the safe fallback.
    stop_reason: str
    root_cause: str
    action: str
    justification: str
    confirm_first: str | None = None   # what a human must check, because the telemetry can't show it
    guardrail: str | None = None       # the guardrail's reason. None: no proposal reached it
    tools_used: list[str]
    seconds: float


@lru_cache
def incidents() -> dict[str, Scenario]:
    loaded = (load_scenario(str(p)) for p in sorted((REPO / "scenarios").glob("*.yaml")))
    return {s.id: s for s in loaded}


@lru_cache
def runbooks() -> RunbookIndex:
    return RunbookIndex()  # built once, shared by all requests


@lru_cache
def model_client():
    return make_client()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/incidents")
def list_incidents() -> list[Incident]:
    return [Incident(id=s.id, alarm=s.seed_alarm) for s in incidents().values()]


# Plain def, not async: the loop blocks for about 30 s, so FastAPI runs it in a worker thread.
@app.post("/incidents/{incident_id}/triage")
def triage(incident_id: str, client=Depends(model_client)) -> Triage:
    scenario = incidents().get(incident_id)
    if scenario is None:
        raise HTTPException(404, f"unknown incident '{incident_id}', see GET /incidents")

    settings = get_settings()
    start = time.perf_counter()
    pad = run_incident(client, scenario, REPO, runbooks(), model=settings.model)
    if pad.error:  # an outage is not a diagnosis, so don't return the fallback as if it were
        raise HTTPException(503, f"model request failed at {settings.base_url} ({pad.error}). "
                                 "Is `make model` running?")
    return Triage(
        incident_id=scenario.id,
        stop_reason=pad.stop_reason,
        root_cause=pad.proposal["root_cause"],
        action=pad.proposal["action"],
        justification=pad.proposal["justification"],
        confirm_first=pad.proposal.get("confirm_first"),
        guardrail=pad.decision.reason if pad.decision else None,
        tools_used=[s.tool for s in pad.trace if s.status == "ok"],
        seconds=round(time.perf_counter() - start, 2),
    )
