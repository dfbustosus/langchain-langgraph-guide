SHELL ?= /bin/bash

PYTHON ?= .venv/bin/python
PIP := $(PYTHON) -m pip
PRE_COMMIT := $(PYTHON) -m pre_commit
PYTEST := $(PYTHON) -m pytest
RUFF := $(PYTHON) -m ruff
MYPY := $(PYTHON) -m mypy

.PHONY: help venv install format format-check lint typecheck test quality check ci precommit-install precommit-run clean

help:
	@printf "Available targets:\n"
	@printf "  venv              Create the local virtual environment\n"
	@printf "  install           Install project and dev dependencies into .venv\n"
	@printf "  format            Auto-format the codebase with Ruff\n"
	@printf "  format-check      Verify formatting without modifying files\n"
	@printf "  lint              Run Ruff lint checks\n"
	@printf "  typecheck         Run mypy in strict mode\n"
	@printf "  test              Run the unit test suite\n"
	@printf "  quality           Run format-check, lint, typecheck, and tests\n"
	@printf "  check             Alias for quality\n"
	@printf "  ci                CI entrypoint; runs the canonical quality contract\n"
	@printf "  precommit-install Install pre-commit hooks locally\n"
	@printf "  precommit-run     Run all pre-commit hooks on tracked files\n"
	@printf "  clean             Remove Python cache directories\n"

venv:
	python3 -m venv .venv

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	$(PRE_COMMIT) install

format:
	$(RUFF) format src tests

format-check:
	$(RUFF) format --check src tests

lint:
	$(RUFF) check src tests

typecheck:
	$(MYPY) src

test:
	$(PYTEST) tests -q

quality: format-check lint typecheck test

check: quality

ci: quality

precommit-install:
	$(PRE_COMMIT) install

precommit-run:
	$(PRE_COMMIT) run --all-files

clean:
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +
