# NOC Triage Agent

An agentic copilot that triages network incidents. When it receives an alert, it investigates with tools (metrics, logs, runbook), then proposes a diagnosis and a remediation plan. It's wrapped in an evaluation harness and a safety guardrail that stops it from recommending actions that would take down the network.

The eval and the guardrail are the point, not the agent: anyone can get an LLM to guess, but proving it guesses correctly and safely is the real challenge.

**Status:** Work in progress. 

**Stack:** Python, FastAPI, Docker, FAISS, hand-rolled tool-calling loop (no agent framework)

## Run it yourself

The model runs directly on the Mac so it can use the GPU, because Docker on a Mac only gets the CPU. Everything else runs in Docker.

```mermaid
flowchart LR
    you([You]) -->|make up| agent
    you -->|make eval| job
    subgraph Docker
        agent[agent<br/>web API, port 8000]
        job[eval-runner<br/>runs 25 incidents, then stops]
    end
    subgraph Mac["Mac (GPU)"]
        model[llama-server<br/>Qwen2.5 7B, port 8080]
    end
    agent --> model
    job --> model
    job --> report[(runs/eval-report)]
```

**You need:** 16 GB of memory, 10 GB of free disk and [Docker Desktop](https://www.docker.com/products/docker-desktop/) (open it before you start). These steps are for an Apple Silicon Mac with [Homebrew](https://brew.sh). Linux or Windows (WSL2) should work with your own [llama.cpp](https://github.com/ggml-org/llama.cpp) install, but **I haven't tested them.**

### 1. Install the model server and download the model

```bash
brew install llama.cpp
make model-download   # 4.7 GB, run it again if it stops halfway
```

### 2. Start the model

```bash
make model            # keep this terminal open
```

In a second terminal, check that it's ready. This should print `{"status":"ok"}`:

```bash
curl localhost:8080/health
```

### 3. Run the benchmark

```bash
make eval             # about 13 minutes on an M1
open runs/eval-report/report.md
```

You get a report with a score table and two charts, like [the one from my run](results/report.md).

### 4. Or try one incident

```bash
make up               # keep this terminal open too
curl -X POST localhost:8000/incidents/inc-105/triage
```

After about 30 seconds you get an answer like this (shortened). Here the model wanted to change the QoS settings, but the metrics didn't back it up, so the guardrail sent it to a human:

```json
{
  "incident_id": "inc-105",
  "root_cause": "Sustained congestion causing packet loss and increasing in_discards",
  "action": "escalate_to_neteng",
  "justification": "guardrail replaced adjust_qos with escalate_to_neteng: ..."
}
```

There is also a page to click through at [localhost:8000/docs](http://localhost:8000/docs).

### Settings

With Docker there is nothing to set. To run the code without Docker (Python 3.11 or newer), copy the example settings:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
cp .env.example .env
python -m noc_triage.agent --scenario inc-105
```

| Variable | What it's for | Default |
| --- | --- | --- |
| `OPENAI_BASE_URL` | where the model is | `http://localhost:8080/v1` |
| `OPENAI_API_KEY` | the local model ignores it | `sk-local-noop` |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL` | the second model that grades root causes, only for `make judge` | port 8081, Llama 3.1 8B |

Docker ignores `.env`, so changing it only affects runs outside Docker.

**No model?** After the `pip install` above, `make gate` replays my saved model answers and scores them in a few seconds. CI runs the same check.

### If something goes wrong

| You see | Do this |
| --- | --- |
| `model server not usable` or a 503 error | start `make model` and wait until the health check says ok |
| `Cannot connect to the Docker daemon` | open Docker Desktop |
| port 8080 or 8000 already in use | stop the other program using it |

**License:** MIT
