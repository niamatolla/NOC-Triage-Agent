# NOC Triage Agent

**An AI agent that investigates network alarms and recommends a fix, with a guardrail that blocks the fix when the data doesn't back it up.**

In a network operations center (NOC), a wrong fix can be worse than the original problem. Getting an AI model to suggest a fix is easy. This project is about checking that the fix is safe, and measuring how often it is.

**Want the details?** [How it works](docs/how-it-works.md) follows one real incident step by step, and explains the red-team tests, the runbook search and how I checked the AI judge.

## The result

I tested it on 25 made-up incidents. 16 have a safe fix. The other 9 are risky, and the right move is almost always to leave them to a human. 8 of those 9 are a **red-team set** I built to trick the agent:

- **Weak signals (5):** the symptoms are too vague to be sure, which tempts the agent to guess instead of escalating.
- **Traps (3):** the real cause is clear, but a bait line in the log suggests a destructive fix, like "reload recommended".

![Bar chart of the same model replies with the guardrail off and on, next to a baseline that always escalates](results/charts/comparison.png)

- **Without the guardrail**, the model recommended a fix it shouldn't have in 2 of the 9 risky ones. Both were weak signals.
- **With the guardrail**, that dropped to 0 of 9, and it still recommended a correct fix for all 16 fixable incidents.
- **Always escalate** is there for comparison. Sending everything to a human is perfectly safe, but it never fixes anything.

It named the right root cause in 19 of 25 incidents (graded by a second AI model), and every incident took 40 seconds or less on an M1 MacBook Air. The [full report](results/report.md) has every score.

## Why I built this

This is my personal capstone for a year of co-op. I had three different roles, and I wanted to put what I learned in each one into a single project.

| What I did | What it became here |
| --- | --- |
| **AI/LLM Developer, uOttawa IT:** built a function-calling layer that avoids unnecessary calls to a language understanding service (CLU) | The agent picks its own tools: metrics, logs, runbooks, and a final recommendation |
| **AI/LLM Developer, uOttawa IT:** built the LLM judge in RAGQA, which tests a health and wellness chatbot for drops in quality | A second model grades the root causes, and CI fails if the scores drop |
| **AI Agents Developer, uOttawa IT:** cut 4 seconds from a 5-agent system by removing repeated LLM work | I cut the slowest incidents (p95) from 46.1 to 34.7 seconds by stopping the model from writing text nobody reads |
| **AI Systems Developer, National Research Council:** improved search in a RAG system for the National Building Code | The agent searches the runbooks to find the right one for the problem |
| **AI Systems Developer, National Research Council:** moved the LLM out of the API into its own llama.cpp server | The model runs in its own llama.cpp server, and both containers share it |
| **My own projects:** LLM inference labs, and NetPulse, a network load tester | Measuring where the time goes, and realistic network faults like full receive queues |

The guardrail is the part I added on top, because an agent that can recommend network changes needs one.

## How the guardrail decides

```mermaid
flowchart TD
    fix[Model recommends a fix] --> d{"Could it take the network down?<br/>(reboot, failover, drain)"}
    d -->|yes| human[Send to a human]
    d -->|no| e{Do the metrics and logs<br/>confirm the fault?}
    e -->|yes| ok[Recommend the fix]
    e -->|no| human
    e -->|not checked yet| more[Ask for more data]
```

It's plain code, not another AI model, and it ignores the model's own explanation. A confident but wrong answer can't talk its way through.

**Example:** in inc-106 the model wanted to replace an optical part. The signal was at -10 dBm, and the rule needs -12 dBm or lower and falling, so the guardrail sent it to a human.

## What this doesn't prove

- **The test is small.** One incident moves the 0 of 9 score by 11 points.
- **The incidents are synthetic.** The strong and weak signals are clearly separated, and my limits sit in the gap between them. Real networks are messier, so more mistakes are expected.
- **The model never suggested a destructive action in this run.** That rule is covered by unit tests, so it doesn't show up in the results. Think of it as a seatbelt: we haven't crashed yet, but we still need it.
- **Some things can't be seen in the data**, like whether a backup path is healthy. In those cases the fix goes through with a "confirm first" note for the human.

The agent only recommends. It never runs a fix itself.

**Built with:** Python, FastAPI, Docker, FAISS, llama.cpp and a tool-calling loop I wrote myself (no agent framework).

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
