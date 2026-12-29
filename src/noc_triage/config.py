"""Central configuration.

One place reads the environment for the model endpoint, so no module ever
hardcodes a URL. Anything that talks to the LLM builds its client from here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    base_url: str   # llama.cpp speaks the OpenAI API, so we point the client here
    api_key: str
    model: str
    timeout: float


@lru_cache
def get_settings() -> Settings:
    return Settings(
        base_url=os.getenv("OPENAI_BASE_URL", "http://localhost:8080/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "sk-local-noop"),
        model=os.getenv("MODEL", "local-model"),
        timeout=float(os.getenv("REQUEST_TIMEOUT", "60")),
    )


@lru_cache
def get_judge_settings() -> Settings:
    """The eval judge: a different model from the agent, on its own port."""
    return Settings(
        base_url=os.getenv("JUDGE_BASE_URL", "http://localhost:8081/v1"),
        api_key=os.getenv("JUDGE_API_KEY", "sk-local-noop"),
        model=os.getenv("JUDGE_MODEL", "llama-3.1-8b-instruct"),
        timeout=float(os.getenv("REQUEST_TIMEOUT", "60")),
    )


def make_client(settings: Settings | None = None):
    """Build an OpenAI client, for the agent's model unless told otherwise."""
    from openai import OpenAI  # lazy import so config loads without a live model

    s = settings or get_settings()
    return OpenAI(base_url=s.base_url, api_key=s.api_key, timeout=s.timeout)


def _masked(key: str) -> str:
    return key[:6] + "…" if len(key) > 6 else "set"


if __name__ == "__main__":
    s = get_settings()
    print("Resolved config:")
    print(f"  OPENAI_BASE_URL = {s.base_url}")
    print(f"  OPENAI_API_KEY  = {_masked(s.api_key)}")
    print(f"  MODEL           = {s.model}")
    print(f"  REQUEST_TIMEOUT = {s.timeout}s")
