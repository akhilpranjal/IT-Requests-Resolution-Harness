.PHONY: install test lint format run evals demo docker docker-run clean

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check .
	python -m ruff format --check .

format:
	python -m ruff check --fix .
	python -m ruff format .

run:
	python -m intake_resolution.cli serve --reload

evals:
	python -m intake_resolution.cli evals --strict

demo:
	python -m intake_resolution.cli demo

docker:
	docker compose build

docker-run:
	docker compose up

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
