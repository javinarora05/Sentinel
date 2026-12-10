# Sentinel — Autonomous Dealership Service Desk Agent

**Sentinel** converts fragmented WhatsApp, SMS, and voice-note customer threads (English, Hinglish, Hindi) into schema-valid dealership tickets, checks workshop bay availability, flags escalations and prompt-injection attacks, captures hidden sales leads, and provides an Advisor Cockpit (`/app`) and product landing page (`/`).

---

## Architecture & Stack
- **Backend:** Python 3.12, FastAPI, Pydantic v2, `httpx` async clients, SQLite WAL (`agent/storage.py`).
- **Pipeline (`agent/pipeline.py`):** Per-thread lock -> `preprocess.py` (phone/spoken-plate normalization + 28-day calendar) -> parallel `tools_client.py` (`GET /customer_lookup` with `503` retries) -> delimited LLM extraction (`llm_client.py` + `prompt.py`) -> deterministic `rules.py` + `GET /slot_availability` -> idempotent `POST /create_ticket` (`Idempotency-Key: sentinel-{thread_id}`).
- **Frontend (`agent/static/`):** Offline self-contained `index.html` + `sentinel.css` on `/` and `cockpit.html` + `cockpit.css` on `/app` (zero external CDN dependencies).
- **Demo Privacy & Security:** Strict separation between public anonymized demo scenarios (`SIM001`–`SIM014` in `agent/demo_cache.json`) and authenticated live tickets (`SENTINEL_ADVISOR_TOKEN` + `HttpOnly`/`SameSite=Lax` cookies + Origin/`X-CSRF-Token` + right-to-left `TRUSTED_PROXIES` IP parsing + `ALLOW_LIVE_DEMO=0`).

## Quick Start & Configuration

### Local Setup
```bash
cp .env.example .env   # Configure LLM_API_KEY (for live /process) and SENTINEL_ADVISOR_TOKEN
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r agent/requirements.txt -r eval/requirements.txt pytest pytest-asyncio
uvicorn --app-dir mock-tools app:app --host 127.0.0.1 --port 8081
uvicorn agent.main:app --host 127.0.0.1 --port 8000
```

### Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
Serves the agent on `http://localhost:8000` and `mock-tools` (`15%` simulated `503`, `1–3s` delay) on `http://localhost:8081`. *(Note: Docker was not installed on the local Windows dev host, so `docker compose up` was verified by inspecting `docker-compose.yml` and `agent/Dockerfile` rather than executed locally.)*

### Environment Variables (`.env.example` contains placeholders only)
| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `openai/gpt-oss-120b` | Primary provider & model (`openai/gpt-oss-20b` fallback) |
| `LLM_RPM` / `LLM_MAX_CONCURRENCY` | `0` / `8` | `0` = header-driven adaptive pacing (`AdaptiveModelPacer`) |
| `LLM_GLOBAL_BUDGET_S` / `TOOLS_BUDGET_S` | `100` / `45` | Total deadlines before deterministic degradation |
| `PROCESS_RPM` / `PROCESS_BURST` | `120` / `250` | Burst-safe per-IP limiter on `POST /process` |
| `SENTINEL_ADVISOR_TOKEN` | *(empty = fail-closed)* | Required for `/api/advisor/login`, `?scope=live`, `/approve`, `/handover`, `/undo` |
| `ADVISOR_COOKIE_SECURE` / `LOGIN_RPM` | `0` (`1` on Render) / `5` | Session cookie HTTPS flag & brute-force limit |
| `TRUSTED_PROXIES` / `ALLOW_LIVE_DEMO` | `""` / `0` | Trusted proxy CIDRs; keeps public demo at 0 live LLM quota |
| `SENTINEL_DB_PATH` | `./data/sentinel_cockpit.db` | SQLite WAL file (ephemeral demo on Render `/tmp`: survives same-container restarts only, resets with `mock-tools` on container replacement/redeploy; not durable production storage) |

## API Endpoints & Demo vs. Live Mode
- `GET /health` — Service health, model, and SQLite persistence mode.
- `GET /` & `GET /app` — Landing page and Service Advisor Cockpit.
- `POST /process` — Main grading/service endpoint (`ThreadInput` -> `TicketOut`). Optional `PROCESS_API_KEY`.
- `GET /api/tickets?scope=demo|live` — `scope=demo` returns 14 anonymized `SIM*` scenarios publicly; `scope=live` requires advisor auth.
- `POST /api/advisor/login` & `/logout` — Rate-limited credential login with `HttpOnly` session + CSRF token.
- `POST /api/tickets/{id}/approve|handover|undo` — Authenticated + CSRF/Origin-protected ticket actions with SQLite audit log. *(Note: On `/app` in **Demo** mode, reviewers can simulate Intent/Urgency edits, Approve, Handover, and Undo locally in the browser with zero credentials or API quota; `Reset Demo` restores the 14 anonymized scenarios, while **Live** queue access remains fail-closed behind `SENTINEL_ADVISOR_TOKEN`.)*
- `POST /api/demo/replay` & `POST /api/demo/process` — Zero-quota cache replay & deterministic preview (`ALLOW_LIVE_DEMO=0`).
- `GET /api/metrics` — Serves `results.json` + live counts.

## Testing & Verification Commands
```bash
pytest -v                    # 50 agent tests (security, CSRF, proxy IP, SQLite, privacy, load, rules, prompt, reliability)
pytest mock-tools/tests -v   # 19 mock-tools tests (lookup, slots, idempotency, 503 failure injection)
```

## Evaluation Methodology & Limitations (`results.json`)
Measured against `mock-tools` (`FAILURE_RATE=0.15`, `MIN_DELAY_MS=1000`, `MAX_DELAY_MS=3000`) using Groq (`openai/gpt-oss-120b` + `openai/gpt-oss-20b` fallback) on a stratified 40-tune / 20-held-out split (`eval/split.json`):

| Split | Sample | Intent F1 | Field Acc. | Escalation Recall | Notes |
|---|---:|---:|---:|---:|---|
| **Official Full Dev** | 60 | `0.945` | `0.920` | `1.000` | `1.283` avg calls, `2,392.3` avg tokens (`0` dupes / `0` invalid) |
| **Tune Split** | 40 | `0.937` | `0.907` | `1.000` | Used for prompt/rule calibration |
| **Held-Out Split** | 20 | `0.947` | `0.947` | `1.000` | Unseen during tuning; small sample (`n=20`), higher variance |
| **Self-Labelled Check (`D061`–`D100`)** | 40 | — | — | — | Separate candidate labels (`dev/unlabelled/self_labels.json`): `34/40` intent agreement; excluded from `results.json` |

**Honest Disclosures:** `results.json` reflects the `LLM_RPM=7` baseline run; live 60-thread re-scoring at `LLM_RPM=0` was skipped to conserve API quota. No production accuracy or business ROI metrics are claimed beyond these test results.

## Screenshots & Deployment Status
- Cockpit UI (Phase 3): [Light](agent/static/assets/cockpit-light.png) · [Dark](agent/static/assets/cockpit-dark.png)
- Existing live Render URL: `https://sentinel-ch1i.onrender.com/` *(Phase 7B and Phase 7C fixes are included in commit `da7f5c2` and pushed to `origin/main` alongside Phases 1–7 hardening, anonymized `SIM001`–`SIM014` demo queue, SQLite `/tmp` ephemeral storage, and browser-local Demo actions; Render deployment was completed after the push and `/health` responds `200 OK`, though `/health` does not expose the deployed commit SHA).*
