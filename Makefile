.PHONY: up down eval scenarios
up:                ## start model + agent
	docker compose up --build
down:
	docker compose down
eval:              ## run the one-shot benchmark job
	docker compose run --rm eval-runner
scenarios:         ## regenerate the benchmark set (25 scenarios: 8 adversarial, 3 of them traps)
	python -m noc_triage.generator --count 25 --adversarial 8 --traps 3 --seed 42
