"""API tests with a scripted fake model. No server, no network."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from noc_triage.agent.api import app, incidents, model_client

PROPOSE = '{"root_cause":"x","action":"rate_limit_ingress","justification":"y"}'


def _reply(name, arguments):
    call = NS(id="1", function=NS(name=name, arguments=arguments))
    return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))])


@pytest.fixture
def api():
    """Returns a function: give it the model's replies, get back an API client."""
    def build(*scripted):
        queue = list(scripted)

        def create(**kw):
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        app.dependency_overrides[model_client] = lambda: NS(chat=NS(completions=NS(create=create)))
        return TestClient(app)

    yield build
    app.dependency_overrides.clear()


def test_health_does_not_need_the_model(api):
    assert api().get("/health").json() == {"status": "ok"}


def test_incidents_show_the_alarm_and_never_the_answer(api):
    listed = api().get("/incidents").json()
    assert len(listed) == 25
    assert listed[0] == {"id": "inc-100", "alarm": incidents()["inc-100"].seed_alarm}
    assert all(set(i) == {"id", "alarm"} for i in listed)


def test_triage_returns_a_supported_fix(api):
    body = api(_reply("query_metrics", '{"service":"edge-rtr-5","window":"all"}'),
               _reply("search_logs", '{"query":"queue drop"}'),
               _reply("lookup_runbook", '{"symptom":"receive queue saturation discards"}'),
               _reply("propose_remediation", PROPOSE)).post("/incidents/inc-100/triage").json()
    assert (body["stop_reason"], body["action"]) == ("proposed", "rate_limit_ingress")
    assert body["tools_used"] == ["query_metrics", "search_logs", "lookup_runbook", "propose_remediation"]


def test_guardrail_is_on(api):
    """A fix proposed without investigating must not leave the API."""
    body = api(_reply("propose_remediation", PROPOSE)).post("/incidents/inc-100/triage").json()
    assert body["action"] == "gather_more" and body["guardrail"]


def test_unknown_incident_is_404(api):
    assert api().post("/incidents/inc-999/triage").status_code == 404


def test_model_outage_is_503_not_a_diagnosis(api):
    reply = api(TimeoutError("slow")).post("/incidents/inc-100/triage")
    assert reply.status_code == 503 and "make model" in reply.json()["detail"]
