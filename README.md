# Agentic AI Engineering with LangChain & LangGraph

## Doctoral Program - PhD in Computer Science (Software Engineering & AI)

A 2-year doctoral-level program designed for senior professionals, covering the full spectrum of agentic AI engineering: from Transformer fundamentals to production-grade multi-agent systems.

## Repository Status

Current implementation baseline:

- Semester 1, Module 01, Week 1 completed: attention, Transformer internals, RoPE, KV-cache, GQA/MQA
- Semester 1, Module 01, Week 2 completed: pre-training, RLHF, DPO, Constitutional AI
- Semester 1, Module 01, Week 3 completed: scaling laws, tokenization, inference, MoE, speculative decoding
- 329 tests passing
- Ruff and mypy configured
- Root Makefile and pre-commit workflow configured
- GitHub Actions configured for quality, security, dependency review, and secret scanning

---

## Program at a Glance

| Attribute | Detail |
|-----------|--------|
| **Duration** | 2 years (4 semesters, 96 weeks) |
| **Schedule** | Daily sessions, 2 hours (Monday-Friday) |
| **Total Hours** | 960 contact hours (480 sessions) |
| **Modules** | 24 modules across 4 semesters |
| **Audience** | Senior engineers (30+ years experience) |
| **Languages** | Python 3.12+ |
| **Core Frameworks** | LangChain 1.x, LangGraph 1.x, LangSmith |

## Semester Overview

### Semester 1: Foundations of LLM Engineering & LangChain (Weeks 1-24)
1. Transformer Architecture & LLM Internals
2. LangChain Core Architecture & LCEL
3. Prompt Engineering & Context Engineering
4. RAG Systems - Foundations to Production
5. Tools, Function Calling & External Integration
6. Observability, Testing & Evaluation

### Semester 2: LangGraph & Agent Architecture (Weeks 25-48)
7. LangGraph Fundamentals
8. Agent Design Patterns (ReAct, Plan-and-Execute, Reflection)
9. Persistence, Human-in-the-Loop & Recovery
10. Multi-Agent Systems
11. Memory Systems for Agents
12. Streaming, Async & Real-Time Systems

### Semester 3: Advanced Patterns & Production Engineering (Weeks 49-72)
13. Advanced RAG Architectures (Self-RAG, CRAG, Graph RAG, Agentic RAG)
14. Production Deployment & Infrastructure
15. Safety, Guardrails & Ethical AI
16. Evaluation at Scale
17. Interoperability Protocols & Cost Engineering
18. Semester Integration & Capstone

### Semester 4: Research Frontiers & Capstone (Weeks 73-96)
19. Fine-Tuning & Model Adaptation (LoRA, RAFT)
20. Reasoning, Planning & Advanced Cognition
21. Emerging Architectures & Multi-Modal Agents
22-24. Final Capstone Project (12 weeks)

## Code Standards

All code in this repository follows:
- **SOLID** principles
- **DRY** (Don't Repeat Yourself)
- **KISS** (Keep It Simple)
- **YAGNI** (You Aren't Gonna Need It)
- Python 3.12+, type-annotated
- Linted and formatted with `ruff`
- Tested with `pytest`

## Repository Structure

```
src/
├── semester_1/
│   └── module_01_transformers/
│       ├── week_1_attention/
│       ├── week_2_pretraining/
│       └── week_3_inference/
└── shared/
docs/
├── COURSE_PLAN.md       # Complete curriculum (480 sessions)
└── RESEARCH_REPORT.md   # LangChain/LangGraph ecosystem research
tests/
└── unit/
```

## Key Research Papers

The program covers 30 foundational papers. See [docs/COURSE_PLAN.md](docs/COURSE_PLAN.md) for the complete reading list.

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Or use the root automation entrypoint:

```bash
make install
```

## Quality Gates

Local verification commands:

```bash
make quality
```

Equivalent explicit commands:

```bash
source .venv/bin/activate
ruff format --check src tests
ruff check src tests
mypy src
python -m pytest tests -q
```

Pre-commit workflow:

```bash
make precommit-install
make precommit-run
```

GitHub automation:

- `.github/workflows/quality.yml`: lint, format check, type check, tests
- `.github/workflows/security.yml`: CodeQL, dependency audit, dependency review
- `.github/workflows/gitleaks.yml`: secret scanning
- `.github/dependabot.yml`: dependency update PRs

## Implemented Modules

- `src/semester_1/module_01_transformers/week_1_attention/`: attention mechanisms, decoder stack, production attention variants, visualizations, demo, tests
- `src/semester_1/module_01_transformers/week_2_pretraining/`: pre-training objective, reward modelling, RLHF, DPO, Constitutional AI, visualizations, demo, tests
- `src/semester_1/module_01_transformers/week_3_inference/`: scaling laws, BPE tokenization, decoding strategies, MoE, speculative decoding, visualizations, demo

## License

MIT
