.PHONY: up down eval
up:                ## start model + agent
	docker compose up --build
down:
	docker compose down
eval:              ## run the one-shot benchmark job
	docker compose run --rm eval-runner
