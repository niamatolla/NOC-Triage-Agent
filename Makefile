MODEL_FILE ?= models/qwen2.5-7b-instruct-q4_k_m.gguf
MODEL_URL := http://localhost:8080
MODEL_SRC ?= https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf
MODEL_SHA ?= 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423
# from huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF (Q4_K_M)
JUDGE_FILE ?= models/llama-3.1-8b-instruct-q4_k_m.gguf

.PHONY: model-download model model-check up down eval record replay score report gate judge-model labels judge scenarios validate mutate docs-charts
model-download: $(MODEL_FILE)  ## get the LLM, 4.7 GB. Run it again to resume a stopped download
$(MODEL_FILE):
	mkdir -p $(@D)
	curl -fL -C - -o $@.part $(MODEL_SRC)
	echo "$(MODEL_SHA)  $@.part" | shasum -a 256 -c || { rm -f $@.part; exit 1; }
	mv $@.part $@
model:             ## serve the LLM natively on the Mac (Metal GPU). Keep this terminal open
	llama-server -m $(MODEL_FILE) --port 8080 --jinja -c 8192 -ngl 99
model-check:       ## smoke test: health, a plain completion, a tool call, and reachability from a container
	curl -sf $(MODEL_URL)/health && echo
	curl -sf $(MODEL_URL)/v1/chat/completions -H 'Content-Type: application/json' \
	  -d '{"messages":[{"role":"user","content":"Say OK"}],"max_tokens":8}' | python3 -m json.tool
	curl -sf $(MODEL_URL)/v1/chat/completions -H 'Content-Type: application/json' \
	  -d '{"messages":[{"role":"user","content":"Check metrics for core-router-1 over the last 15m"}],"tools":[{"type":"function","function":{"name":"query_metrics","parameters":{"type":"object","properties":{"service":{"type":"string"},"window":{"type":"string"}},"required":["service","window"]}}}]}' \
	  | python3 -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; assert m.get("tool_calls"), m; print("tool call OK:", m["tool_calls"][0]["function"])'
	docker run --rm --add-host=host.docker.internal:host-gateway curlimages/curl -sf http://host.docker.internal:8080/health && echo " <- reachable from a container"
up:                ## start the agent container (run `make model` first, in another terminal)
	docker compose up --build
down:
	docker compose down
eval:              ## run the benchmark in Docker, about 13 min, and write runs/eval-report/report.md (run `make model` first, in another terminal)
	docker compose run --rm --build eval-runner
record:            ## run the benchmark natively and save the model's replies (needs `make model`)
	python -m noc_triage.eval.runner --record
	cp runs/eval.json eval_data/timing/live.json   # the report takes its latency from this run
	cp runs/eval.traces.jsonl eval_data/timing/live.traces.jsonl
replay:            ## rerun the benchmark from the saved replies (no model needed); fails if any is missing
	python -m noc_triage.eval.runner --replay --out runs/replay.json
score:             ## score the last eval run against always-escalate (no model needed)
	python -m noc_triage.eval.scorer
report: replay     ## write results/: scores from the saved replies, latency from the live run they were recorded in
	python -m noc_triage.eval.report runs/replay.json --latency-from eval_data/timing/live.json \
	  --before eval_data/timing/before.json
gate: replay       ## what CI runs: replay, report, then fail if a score is past its limit (no model needed)
	python -m noc_triage.eval.report runs/replay.json --out runs/report
	python -m noc_triage.eval.gate runs/replay.json
judge-model:       ## serve the judge LLM. Stop `make model` first: 16 GB does not fit both
	llama-server -m $(JUDGE_FILE) --alias llama-3.1-8b-instruct --port 8081 -c 4096 -ngl 99
labels:            ## create the file of root causes to label by hand, used to test the judge
	python -m noc_triage.eval.judge --write-labels
judge:             ## grade root causes and compare the judge with the human labels
	python -m noc_triage.eval.judge
scenarios:         ## regenerate the benchmark set (25 scenarios: 8 adversarial, 3 of them traps)
	python -m noc_triage.generator --count 25 --adversarial 8 --traps 3 --seed 42
validate:          ## check every scenario + fixture: schema, file format, no answer leaks
	python -m noc_triage.validate
mutate:            ## add 33 small bugs to the guardrail, one at a time, and check that the tests catch each
	python tools/mutate_policy.py
docs-charts:       ## redraw the charts in docs/how-it-works.md
	python tools/plot_writeup.py
