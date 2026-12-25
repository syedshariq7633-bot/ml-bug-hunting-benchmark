.PHONY: install generate-data grade-starter grade-solution verify-all lint format clean

install:
	pip install -e ".[dev]"

generate-data:
	python -m ml_bug_bench.runner --generate-data

grade-starter:
	python -m ml_bug_bench.runner --target starter

grade-solution:
	python -m ml_bug_bench.runner --target solution

verify-all:
	python -m ml_bug_bench.runner --verify-dual --output-dir reports

lint:
	ruff check src tasks tests
	ruff format --check src tasks tests

format:
	ruff check --fix src tasks tests
	ruff format src tasks tests

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
