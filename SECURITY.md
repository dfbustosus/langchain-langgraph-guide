# Security Policy

## Supported Scope

Security issues in the following areas should be reported:

- GitHub Actions workflows
- dependency vulnerabilities
- secret exposure
- unsafe repository automation or credential handling
- code that could lead to insecure defaults in the teaching material

## Reporting

Do not open a public issue for a real security problem.

Report it privately through GitHub Security Advisories or directly to the repository maintainer.

Include:

- affected files
- exact reproduction steps
- impact assessment
- any proposed remediation

## Repository Security Controls

This repository uses:

- CodeQL for static security analysis
- dependency review on pull requests
- `pip-audit` for Python dependency auditing
- Gitleaks for secret scanning
- Dependabot for dependency update automation

## Expectations

- secrets must never be committed, even temporarily
- workflow changes must follow least-privilege permissions
- dependency upgrades should be verified, not blindly merged