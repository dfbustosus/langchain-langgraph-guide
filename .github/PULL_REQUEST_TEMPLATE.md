## Summary

Describe the change clearly.

## Motivation

Why is this change needed?

## Scope

- [ ] Code
- [ ] Tests
- [ ] Documentation
- [ ] CI / repository infrastructure

## Verification

Provide the exact commands run and their outcomes.

```bash
ruff check src/ tests/
ruff format --check src/ tests/
mypy src/
python -m pytest tests/ -q
```

## Checklist

- [ ] I updated tests for behavior changes
- [ ] I updated documentation where needed
- [ ] I did not introduce unrelated refactors
- [ ] CI should pass with no manual intervention
