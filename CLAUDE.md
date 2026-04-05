# Project: Agentic AI Engineering with LangChain & LangGraph

## What This Is

A 2-year doctoral-level course on agentic AI engineering. Code in this repo serves as both teaching material and reference implementations for PhD students with 30+ years of software engineering experience.

## Code Standards

- Python 3.12+, fully type-annotated (strict mypy)
- Follow SOLID, DRY, KISS, YAGNI rigorously
- Lint with `ruff`, format with `black`, test with `pytest`
- All implementations must be mathematically precise with docstrings explaining the theory
- No tutorial-level code — every file should be production-quality

## Repository Layout

- `src/semester_N/module_NN_name/week_N_topic/` — weekly code modules
- `tests/unit/semester_N/module_NN/` — corresponding tests
- `docs/` — course plan and research reports

## Running

```bash
pip install -e ".[dev]"
pytest
ruff check src/ tests/
```

## Current Focus

Building Semester 1, Module 1: Transformer Architecture & LLM Internals.
Week 1: Attention mechanisms, multi-head attention, minimal Transformer decoder, all from scratch in NumPy.
