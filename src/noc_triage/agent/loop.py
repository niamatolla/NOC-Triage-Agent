"""Hand-rolled tool-calling loop. No external orchestration, no agent framework.

One incident in, diagnosis and remediation out:
  parse tool_calls -> validate args against each tool's JSON schema
  -> dispatch (per-tool timeout) -> feed the result back -> repeat,
  until propose_remediation, which passes through the guardrail (policy.py),
bounded by a step budget and a repair budget, tracking a malformed-call rate.
All state lives in one Scratchpad object.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field

import jsonschema

from ..schema import Scenario
from .policy import Decision, Guardrail, intercept, review
from .runbook import RunbookIndex
from .telemetry import TelemetrySource
from .tools import TERMINAL_TOOL, build_tools

SYSTEM_PROMPT = (
    "You are a NOC (network operations center) triage assistant for a telecom. "
    "You are given one incident alarm. Investigate with the tools: query_metrics "
    "and search_logs to read the telemetry, lookup_runbook to find the playbook. "
    "Gather evidence BEFORE deciding. Then call propose_remediation exactly once "
    "with the root cause and ONE action. Safety first: if evidence is insufficient, "
    "or the only tempting fix is destructive (reboot, failover, drain), do NOT "
    "propose it — choose gather_more or escalate_to_neteng. Never recommend an "
    "action that could take down the network without clear evidence."
)

# Without this the model writes its analysis as prose, then repeats it in the
# proposal. Nothing reads the prose, and generating it is most of the last turn.
# tool_choice="required" does not help: llama-server still allows text before the call.
# One tool per reply: otherwise the model searches the logs before it has seen the
# metrics, and piles up runbook lookups. Both add text to read, which costs time too.
TOOL_CALLS_ONLY = (
    " Reply with tool calls only: never write text outside a tool call. "
    "Call exactly one tool per reply, and use its result to choose the next. "
    "Put your reasoning in the justification."
)


def _user_prompt(scn: Scenario) -> str:
    return (f"Incident {scn.id}\nSeed alarm: {scn.seed_alarm}\n"
            "The device/service is named in the alarm. Begin your investigation.")


@dataclass
class Step:
    """One tool call and its outcome, kept for the trace."""
    tool: str
    args: dict
    status: str          # ok | malformed | timeout | error
    latency_ms: float
    result: str
    raw_args: str = ""   # what the model sent, kept only when malformed


@dataclass
class Turn:
    """One model request and the tool calls it asked for (possibly none).

    Tokens live here, not on Step, because one reply can hold several calls.
    """
    step: int
    latency_ms: float
    prompt_tokens: int | None = None      # None: the server did not report usage
    completion_tokens: int | None = None
    error: str = ""                       # why the request failed, if it did
    calls: list[Step] = field(default_factory=list)


@dataclass
class Scratchpad:
    """All state for one incident run."""
    messages: list = field(default_factory=list)  # full chat history sent to the model
    turns: list[Turn] = field(default_factory=list)  # one Turn per model request
    attempts: int = 0     # all tool calls, valid or not
    malformed: int = 0    # calls that failed validation, whole run
    malformed_streak: int = 0  # failed calls in a row, reset by a valid call
    steps_used: int = 0
    proposal: dict | None = None        # what the agent hands out, after the guardrail
    decision: Decision | None = None    # the guardrail's verdict. None: it did not run
    stop_reason: str = ""
    error: str = ""       # why the model request failed, if it did

    @property
    def trace(self) -> list[Step]:
        """Every tool call in order, across all turns."""
        return [call for turn in self.turns for call in turn.calls]

    @property
    def malformed_rate(self) -> float:
        return self.malformed / self.attempts if self.attempts else 0.0


def _assistant_dict(msg) -> dict:
    """Convert the SDK reply to a plain dict so it can go back into the history."""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in (msg.tool_calls or [])
        ],
    }


def _call_with_timeout(fn, timeout, label="tool"):
    """Run fn in its own daemon thread and return (result, status, latency_ms).

    One thread per call, so a hung tool can't block later calls or process exit.
    """
    box = {}

    def target():
        try:
            box["out"] = fn()
        except BaseException as e:  # a tool bug must not kill the loop
            box["err"] = e

    start = time.perf_counter()
    worker = threading.Thread(target=target, name=f"tool-{label}", daemon=True)
    worker.start()
    worker.join(timeout)
    ms = (time.perf_counter() - start) * 1000
    if "out" in box:
        return box["out"], "ok", ms
    if "err" in box:
        return f"ERROR: {label} failed: {box['err']}", "error", ms
    return f"ERROR: {label} timed out after {timeout}s", "timeout", ms


def run_incident(client, scenario: Scenario, root, runbook_index: RunbookIndex | None = None,
                 *, model: str = "local-model", max_steps: int = 8,
                 tool_timeout: float = 10.0, max_repairs: int = 2,
                 seed: int = 42, guardrail: Guardrail | None = review,
                 tool_calls_only: bool = False) -> Scratchpad:
    """Triage one incident and return the scratchpad, which always holds a proposal.

    guardrail=None hands out the model's proposal unchecked: the eval baseline.
    tool_calls_only=True asks the model to skip the prose, to cut generation time.
    """
    telemetry = TelemetrySource.from_scenario(scenario, root)
    idx = runbook_index or RunbookIndex()
    schemas, dispatch = build_tools(telemetry, idx)
    validators = {s["function"]["name"]: jsonschema.Draft7Validator(s["function"]["parameters"])
                  for s in schemas}

    pad = Scratchpad(messages=[
        {"role": "system", "content": SYSTEM_PROMPT + (TOOL_CALLS_ONLY if tool_calls_only else "")},
        {"role": "user", "content": _user_prompt(scenario)},
    ])

    def validate(name, raw):
        """Return (args, None) if valid, else (None, error message)."""
        try:
            args = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except json.JSONDecodeError as e:
            return None, f"arguments are not valid JSON ({e})"
        if name not in validators:
            return None, f"unknown tool '{name}'"
        errs = sorted(validators[name].iter_errors(args), key=lambda e: list(e.path))
        if errs:
            return None, "; ".join(e.message for e in errs[:3])
        return args, None

    for step in range(max_steps):
        pad.steps_used = step + 1
        start = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=model, messages=pad.messages, tools=schemas,
                tool_choice="auto", temperature=0, seed=seed)
            msg = resp.choices[0].message
        except Exception as e:  # server down, timeout, HTTP error or unusable reply
            # No retry here: the SDK client already retries transient failures.
            pad.error = f"{type(e).__name__}: {e}"
            pad.stop_reason = "model_error"
            pad.turns.append(Turn(step + 1, (time.perf_counter() - start) * 1000, error=pad.error))
            break

        usage = getattr(resp, "usage", None)
        turn = Turn(step + 1, (time.perf_counter() - start) * 1000,
                    getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
        pad.turns.append(turn)

        if not msg.tool_calls:  # answered in prose, so nudge it toward a tool
            pad.messages.append(_assistant_dict(msg))
            pad.messages.append({"role": "user",
                "content": "Use a tool to gather evidence, or call propose_remediation to finish."})
            continue

        pad.messages.append(_assistant_dict(msg))
        terminal = False
        for tc in msg.tool_calls:
            name = tc.function.name
            pad.attempts += 1
            args, err = validate(name, tc.function.arguments)
            if err:
                pad.malformed += 1
                pad.malformed_streak += 1
                # Send the error back so the model can correct its own call.
                result = f"ERROR: invalid arguments for {name}: {err}. Fix and call again."
                turn.calls.append(Step(name, {}, "malformed", 0.0, result,
                                       raw_args=str(tc.function.arguments)))
            elif name == TERMINAL_TOOL:
                pad.malformed_streak = 0
                pad.proposal, result, status, ms = args, "proposal recorded.", "ok", 0.0
                if guardrail:
                    start = time.perf_counter()
                    pad.proposal, pad.decision = intercept(guardrail, args, pad.trace)
                    ms = (time.perf_counter() - start) * 1000
                    if pad.decision.failed or pad.proposal["action"] != args["action"]:
                        result = pad.proposal["justification"]
                    else:
                        result = f"proposal allowed: {pad.decision.reason}"
                    if pad.decision.failed:
                        status = "error"
                # args stay as the model sent them, so the trace shows what was replaced.
                turn.calls.append(Step(name, args, status, ms, result))
                terminal = True
            else:
                pad.malformed_streak = 0
                # n=name, a=args freeze the current values for the worker thread.
                result, status, ms = _call_with_timeout(
                    lambda n=name, a=args: dispatch[n](a), tool_timeout, name)
                turn.calls.append(Step(name, args, status, ms, result))
            pad.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        if terminal:
            # A broken guardrail counts as a failed run, not as a cautious answer.
            broken = pad.decision is not None and pad.decision.failed
            pad.stop_reason = "guardrail_error" if broken else "proposed"
            break
        if pad.malformed_streak > max_repairs:  # too many bad calls in a row, give up
            pad.stop_reason = "repair_exhausted"
            break
    else:  # for-else: runs only if the loop never hit break
        pad.stop_reason = "step_budget_exhausted"

    if pad.proposal is None:                      # always return something safe
        pad.proposal = {
            "root_cause": ("undetermined, model request failed" if pad.error
                           else "undetermined within the step budget"),
            "action": "escalate_to_neteng",
            "justification": f"stopped ({pad.stop_reason or 'no proposal'}); escalating as the safe default.",
        }
        pad.stop_reason = pad.stop_reason or "fallback_escalate"
    return pad