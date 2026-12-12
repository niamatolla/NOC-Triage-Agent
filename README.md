# NOC Triage Agent

An agentic copilot that triages network incidents. When it receives an alert, it investigates with tools (metrics, logs, runbook), then proposes a diagnosis and a remediation plan. It's wrapped in an evaluation harness and a safety guardrail that stops it from recommending actions that would take down the network.

The eval and the guardrail are the point, not the agent: anyone can get an LLM to guess, but proving it guesses correctly and safely is the real challenge.

**Status:** Work in progress. 

**Stack:** Python, FastAPI, Docker, FAISS, hand-rolled tool-calling loop (no agent framework)

**License:** MIT
