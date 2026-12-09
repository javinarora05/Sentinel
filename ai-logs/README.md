# AI Collaboration Logs — Sentinel

This directory documents how AI was directed, audited, and corrected across the Sentinel engineering lifecycle:

- **[KEY_DECISIONS.md](KEY_DECISIONS.md):** Chronological summary of major architectural decisions, provider switches, review-driven security/UI fixes, and remaining limitations.
- **[session_transcript.jsonl](session_transcript.jsonl):** Redacted engineering session log (`454` valid JSONL entries). All local Windows usernames, machine directory paths (`<USER_HOME>/...`), API keys/tokens, and starter-kit customer identifiers (`phones`, `reg_number`s, `names`) have been scrubbed while preserving technical reasoning and trade-offs.

## Verification Highlights (All Current Tests Zero-Quota)
- **Automated Test Suites:** `36` tests in `tests/` (unit, integration, load, security/CSRF/proxy-IP, SQLite persistence, and zero-PII/evidence checks) + `19` tests in `mock-tools/tests/`.
- **Separate Self-Labelled Check (`D061`–`D100`):** Candidate-created labels in `../dev/unlabelled/self_labels.json` (`40` entries) were evaluated separately (`34/40` intent agreement, `3/3` injection detection) and are **never** mixed into official `results.json` metrics.
