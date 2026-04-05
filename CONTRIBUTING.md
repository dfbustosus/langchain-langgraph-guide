# Contributing

## Standards

This repository is not a casual code dump. Every contribution is expected to be:

- mathematically correct
- production-quality Python
- fully type-annotated
- covered by tests when behavior changes
- aligned with the repository structure by semester, module, and week

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Required Local Checks

Run these before opening a pull request:

```bash
ruff check src/ tests/
ruff format --check src/ tests/
mypy src/
python -m pytest tests/ -q
pre-commit run --all-files
```

## Contribution Rules

- Keep changes scoped. Do not mix infrastructure work with unrelated code edits.
- Fix root causes rather than adding surface-level patches.
- Update README or module runbooks when commands, expectations, or outputs change.
- Do not weaken tests or lint rules to force green CI without technical justification.
- Preserve the educational intent: implementations should remain explicit and inspectable.

## Pull Requests

- Use the pull request template.
- Provide exact verification commands you ran.
- Explain any trade-offs or non-obvious design decisions.
- If a change touches `.github`, document the operational consequence.