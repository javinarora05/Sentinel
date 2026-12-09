# Key Engineering Decisions Log — Sentinel

Chronological record of major design choices, human steering interventions, alternatives rejected, review-driven hardenings, and open limitations from the development transcript (`session_transcript.jsonl`).

## 1. Architecture & Provider Steering
- **Single-Call Structured Extraction vs. Multi-Turn Tool Calling:** Rejected multi-turn ReAct tool loops because 3–5 calls per thread quickly exhausted free-tier TPM caps; chose parallel CRM phone/reg/name pre-lookup (`tools_client.py`), one schema-strict delimited JSON extraction (`prompt.py`), deterministic rule validation (`rules.py`), and code-controlled slot verification (`pipeline.py`).
- **Gemini `403` -> OpenRouter Limit -> Groq Switch:** Initial Gemini API key returned `403`, and uncredited OpenRouter `:free` capped at `50 RPD` (insufficient for 60 dev + 200 hidden threads). Switched default provider to Groq free tier (`openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback), measuring `1,000 RPD` / `8,000 TPM` per model from response headers.
- **`reasoning_effort="low"` Optimization:** Steering Groq `gpt-oss` to `reasoning_effort="low"` cut reasoning tokens on `D001` from `511` to `194`, helping keep baseline evaluation at `1.283` avg calls and `2,392.3` avg tokens per thread.
- **UI Domain Fixes from Manual Testing:** Added explicit vehicle & requested-slot capture context after manual testing caught CRM auto-substitution hiding user-mentioned vehicles/slots when a customer inquired about an unlisted model.

## 2. Adversarial Review & Hardening (Phases 1–5)
- **Adaptive Header-Driven Pacing (Replacing Fixed `LLM_RPM=7`):** Replaced fixed low concurrency/RPM defaults with `LLM_RPM=0`, `LLM_MAX_CONCURRENCY=8`, `AdaptiveModelPacer` (reading `x-ratelimit-remaining-*` and `retry-after`), semaphore release before `429` sleeps, and secondary-model spillover verified by `200`-thread and `50`-thread simulated load tests (`tests/test_load.py`).
- **Security-First Endpoint & Proxy Hardening:** Added fail-closed `SENTINEL_ADVISOR_TOKEN` auth, HMAC `HttpOnly`/`SameSite=Lax` cookie sessions, Origin + `X-CSRF-Token` checks, login brute-force throttling (`5 RPM`), right-to-left CIDR `TRUSTED_PROXIES` IP resolution, `TokenBucketLimiter` on `/process` (`250` burst), early `Content-Length` payload caps, security headers, and strict isolation of live customer tickets (`?scope=live`) from public demo data.
- **SQLite Cockpit Persistence:** Added `agent/storage.py` (WAL mode) for live cockpit records and advisor audit trails, explicitly distinguishing same-container process restarts from ephemeral container replacement on Render free tier unless a Persistent Disk is attached.
- **Demo Anonymization & Zero-Quota Isolation:** Replaced all real dev customer records in `demo_cache.json`, `demo_threads/`, and `index.html` with 14 synthetic Hinglish/Hindi/English scenarios (`SIM001`–`SIM014`), fixed `SIM012`'s ambiguous booking state, disabled `ALLOW_LIVE_DEMO` by default, and enforced automated PII/substring evidence tests (`tests/test_privacy.py`).
- **Cockpit (`/app`), Landing (`/`) & Offline CSS:** Redesigned `/app` (CRM card, human labels, tab counts, inline evidence, `"Instruction Ignored"` banner, suggested replies, Undo/audit trail, mobile bottom bar) and `/` (offline self-hosted `sentinel.css` removing Tailwind CDN dependency, real Cockpit screenshots, honest evaluation split table), audited via Playwright at `1440x900` and `390x844` (Light & Dark).

## 3. Remaining Limitations
- `results.json` still reflects the completed `LLM_RPM=7` baseline (`0.9445` intent F1) because live 60-thread Groq re-scoring after switching defaults to `LLM_RPM=0` was stopped at `D025` to conserve remaining API quota.
- Both `index.html` and `cockpit.html` now use self-hosted offline CSS (`sentinel.css`, `cockpit.css`) with zero external CDN requests.
- Local `docker` CLI is unavailable on the development Windows host, so `docker compose up` could not be executed locally here.
