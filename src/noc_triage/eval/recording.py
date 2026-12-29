"""Record the agent model's replies once, then replay them with no model.

    python -m noc_triage.eval.runner --record   # real model, saves its replies
    python -m noc_triage.eval.runner --replay   # saved replies only, for CI

Only the model is replaced. The loop, the tools and the validation still run,
so a replay tests today's code against the replies the model gave.

Each reply is stored under a hash of the full request: messages, tool schemas,
model name, seed and temperature. The messages include tool results, so a
changed prompt, tool or fixture no longer matches and the replay stops.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from openai.types.chat import ChatCompletion


class ReplayMiss(BaseException):
    """A replay needed a reply that was never recorded.

    Not an Exception on purpose: the loop turns those into a failed incident
    and carries on, but a miss means the whole recording is out of date.
    """


def request_key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


class _Client:
    """The one part of the OpenAI client that the loop uses."""

    def __init__(self):
        self.replies: dict[str, dict] = {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request) -> ChatCompletion:
        key = request_key(request)
        if key not in self.replies:
            self.replies[key] = self._fetch(request)
        # Always rebuilt from the saved form, so recording and replaying see the same reply.
        return ChatCompletion.model_validate(self.replies[key])

    def _fetch(self, request: dict) -> dict:
        raise NotImplementedError


class RecordingClient(_Client):
    """Calls the real model and keeps every reply."""

    def __init__(self, client):
        super().__init__()
        self._client = client

    def _fetch(self, request: dict) -> dict:
        return self._client.chat.completions.create(**request).model_dump(mode="json", exclude_unset=True)

    def save(self, path: Path, *, served_model: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"served_model": served_model, "replies": self.replies}, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(path)  # atomic, so an interrupted save can't corrupt the recording


class ReplayClient(_Client):
    """Answers from a recording and never calls a model."""

    def __init__(self, path: Path):
        super().__init__()
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.replies, self.served_model = saved["replies"], saved["served_model"]

    def _fetch(self, request: dict) -> dict:
        raise ReplayMiss("no recorded reply for this request. The prompt, tools, fixtures, model name "
                         "or seed changed since the recording. Run `make record` and commit the new file.")
