.PHONY: install lint test check ingest validate run eval docker-build docker-up help

help:  ## Show the available commands
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-13s %s\n", $$1, $$2}'

install:  ## Install dependencies into the active virtual environment
	pip install -r requirements.txt

lint:  ## Lint with ruff
	ruff check .

test:  ## Run the offline test suite with coverage
	pytest

check: lint test  ## Lint and test (what CI runs)

validate:  ## Check the pages in data/docs without building anything
	python -m app.ingest --validate

ingest:  ## Build the search index from data/docs
	python -m app.ingest

run:  ## Start the API on http://localhost:8000
	uvicorn app.main:app --port 8000

eval:  ## Full evaluation with the LLM (needs GROQ_API_KEY and GROQ_MODEL in .env)
	python -m eval.run --delay 20

docker-build:  ## Build the Docker image
	docker compose build

docker-up:  ## Start the service in Docker (run the ingest step first)
	docker compose up -d
