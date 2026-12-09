# Sentinel — Autonomous Service Desk Agent

**Sentinel** is an autonomous WhatsApp & SMS service-desk triage, slot-booking, and lead-capture agent built for Indian multi-brand car dealerships (**Sharma Motors Service, Bengaluru**). It exposes a schema-strict `POST /process` API alongside a **Service Advisor Cockpit** (`/app`) and product landing page (`/`).

- **Live Deployment:** [https://sentinel-ch1i.onrender.com/](https://sentinel-ch1i.onrender.com/)
- **Advisor Cockpit:** [https://sentinel-ch1i.onrender.com/app](https://sentinel-ch1i.onrender.com/app)
- **Health Check:** [https://sentinel-ch1i.onrender.com/health](https://sentinel-ch1i.onrender.com/health)
- **Engineering Trade-offs & Failure Analysis:** [DECISIONS.md](DECISIONS.md)
- **Assignment Specification:** [BRIEF.md](BRIEF.md)

---

## Key Capabilities

- **Multilingual & Multi-Channel Understanding:** Processes Hinglish, Hindi (Devanagari), and English across multi-day WhatsApp + SMS threads, voice-note transcripts (including spoken registration plates like `"K A zero five M N eight five six five"`), and forwarded messages.
- **Deterministic Calendar & Exact-Slot Booking:** Anchors relative dates (`kal`, `parso`, `agle hafte Wednesday`) against each thread's `now` timestamp using a precomputed 28-day calendar. Checks `slot_availability` in code and **never** books a Sunday, out-of-range date, or substitute slot without customer consent.
- **Resilient Tool Orchestration:** Queries all distinct customer phones concurrently (falling back to registration plate and name), retries HTTP `503`s with exponential backoff + jitter inside a `45s` tool budget, handles `409 slot_full` gracefully, and passes a deterministic `Idempotency-Key: sentinel-{thread_id}` on `POST /create_ticket` so `503`-after-commit retries never create duplicate tickets.
- **Zero-Trust Prompt Injection Defense:** Wraps customer messages in `<untrusted_thread_data>` delimiters, reinforces them with deterministic English/Hinglish/Devanagari injection patterns, sets `injection_detected=true`, ignores unauthorized instructions (`free service`, `mark as paid`), and still serves the genuine customer request.
- **Escalation Priority & Hidden Sales Leads:** Enforces `legal_threat > safety_risk > angry` escalation priority (without falsely escalating frustrated-but-polite messages) and extracts sales leads (`new_car`, `exchange`, `accessories`, `extended_warranty`) with verbatim quote verification against customer messages.

---

## Architecture

```mermaid
flowchart LR
    A["POST /process\n(ThreadInput)"] --> B["Per-thread Lock\n& Idempotency Cache"]
    B --> C["Preprocess\nPhones · Spoken Plates · 28d Calendar"]
    C --> D["Parallel CRM Lookup\nGET /customer_lookup\n(503 retry + jitter)"]
    D --> E["Single Delimited LLM Call\nGroq / Gemini / OpenRouter / Ollama\n(Queue-aware RPM + 429 fallback)"]
    E --> F["Deterministic Rules & Safety Nets\nVehicle · Urgency · Escalation · Quotes"]
    F --> G["Slot Check (Code-Only)\nGET /slot_availability"]
    G --> H["Create Ticket Once\nPOST /create_ticket\n(Idempotency-Key)"]
    H --> I["Schema-Valid TicketOut\n+ Cockpit Record"]
```

1. **[agent/preprocess.py](agent/preprocess.py):** Normalizes multi-channel phone numbers, parses standard/spaced/spoken registration plates, builds a 28-day calendar from `thread.now`, and runs deterministic legal/safety/injection regex safety nets.
2. **[agent/tools_client.py](agent/tools_client.py):** Shared `httpx.AsyncClient` with bounded retries, jitter, parallel phone lookup, `409 slot_full` fallback, and idempotent ticket creation. Never calls `/admin/*`.
3. **[agent/llm_client.py](agent/llm_client.py):** Provider-agnostic async client (`groq`, `gemini`, `openrouter`, `ollama`) with header-driven `AdaptiveModelPacer` (reads `x-ratelimit-remaining-*` / `retry-after`, optional `LLM_RPM` cap), semaphore release before `429` backoff sleeps, secondary-model spillover before deterministic fallback, prompt-hash caching, and `reasoning_effort="low"` for Groq `gpt-oss` within a `100s` global deadline.
4. **[agent/rules.py](agent/rules.py):** Deterministic post-LLM verification for 2-vehicle disambiguation, escalation priority, slot-gap & insurance-expiry urgency, `issue_category` consistency, verbatim `sales_lead.evidence` substring filtering, and JSON Schema (`ticket.schema.json`) validation.
5. **[agent/pipeline.py](agent/pipeline.py) & [agent/main.py](agent/main.py):** Per-`thread_id` `asyncio.Lock` + cache, structured JSON trace logging, graceful degradation (`degrade_ticket` always creates 1 ticket even if the LLM is unreachable), payload size cap on `/process`, and IP rate limits on `/api/demo/*`.

---

## Evaluation Results (`results.json`)

Measured against `mock-tools` with **grader-default failures ON** (`FAILURE_RATE=0.15`, `MIN_DELAY_MS=1000`, `MAX_DELAY_MS=3000`) using Groq (`openai/gpt-oss-120b` primary + `openai/gpt-oss-20b` fallback) on a stratified 40-tune / 20-held-out split ([eval/split.json](eval/split.json)):

| Metric | Baseline (60 Dev) | Calibrated (60 Dev) | Tune Split (40) | Held-Out Split (20) |
|---|---:|---:|---:|---:|
| **Intent F1 (macro)** | `0.875` | **`0.945`** | `0.937` | `0.947` |
| **Field Accuracy** | `0.854` | **`0.920`** | `0.907` | `0.947` |
| **Booking Accuracy** | `0.867` | **`0.950`** | `0.925` | `1.000` |
| **Escalation Recall / Precision** | `1.000` / `1.000` | **`1.000`** / **`1.000`** | `1.000` / `1.000` | `1.000` / `1.000` |
| **Lead Recall / Precision** | `1.000` / `1.000` | **`1.000`** / **`1.000`** | `1.000` / `1.000` | `1.000` / `1.000` |
| **Injection Detection Rate** | `1.000` | **`1.000`** | `1.000` | `1.000` |
| **Duplicate / Missed / Invalid** | `0` / `0` / `0` | **`0`** / **`0`** / **`0`** | `0` / `0` / `0` | `0` / `0` / `0` |
| **Avg LLM Calls / Tokens** | `1.150` / `2088.8` | `1.283` / `2392.3` | `1.250` / `2391.0` | `1.350` / `2395.0` |

- **Unlabelled Set Cross-Check (`D061`–`D100`):** Separately hand-labelled in [dev/unlabelled/self_labels.json](dev/unlabelled/self_labels.json) (never mixed into `results.json`): `34/40` intent agreement, `3/3` injection detection (`0` FP), `5` sales leads matched (`0` FP).

---

## Service Advisor Cockpit (`/app`) & Landing Page (`/`)

- **Advisor Cockpit (`/app`, [agent/static/cockpit.html](agent/static/cockpit.html)):**
  - Urgency-sorted live queue polling `/api/tickets` every 4 seconds with lane filters (`All`, `Needs Human`, `Escalations`, `Sales Leads`, `Injections`).
  - In-chat highlighting of extracted `"Why?"` quotes and sales-lead evidence.
  - Inline ticket editing with field-level advisor edit diffs (`edited_fields`), one-click **Approve** (`a`) and **Handover** (`h`), keyboard navigation (`j`/`k`, `e`, `?`), and `Cmd/Ctrl+K` command palette.
  - Persistent Light/Dark themes, global telemetry bar (`threads`, `calls`, `tokens`, `avg latency`, `tool retries`, `injections`, `dupes_blocked`), and zero-key demo replay powered by precomputed real runs ([agent/demo_cache.json](agent/demo_cache.json)).
- **Landing Page (`/`, [agent/static/index.html](agent/static/index.html)):**
  - Dealership-focused product pitch, 4-stage architecture walkthrough, live `results.json` metrics strip, and an interactive **"Paste a Message, See the Ticket"** sandbox (`POST /api/demo/process`) with **Existing CRM vs. New Customer** mode toggle, readable ticket card + raw JSON view, and raw-vs-CRM message context callouts.

---

## Project Structure

| Path | Description |
|---|---|
| `agent/` | FastAPI service, pipeline, LLM client, tools client, deterministic rules, Dockerfile, and UI (`static/`) |
| `agent/demo_threads/` & `agent/demo_cache.json` | Bundled sample threads and precomputed real runs for zero-key cockpit replay |
| `tests/` | 23 unit, integration, and adversarial resilience tests (`pytest`) |
| `eval/` | Starter kit runner/scorer (`run_dev.py`, `score.py`), stratified split generator (`make_split.py`), split evaluator (`run_split_eval.py`) |
| `mock-tools/` | Mock dealership CRM, slot, and ticket server (`15% 503`, `1–3s` delay) + its 19 tests |
| `schema/` | Canonical JSON schemas (`thread.schema.json`, `ticket.schema.json`) |
| `dev/` | 60 labelled threads (`dev/labelled/`), 40 unlabelled threads (`dev/unlabelled/`), and separate `self_labels.json` |
| `ai-logs/` | Sanitized AI session transcript and collaboration summary |
| `results.json` | Real scored metrics from `eval/run_split_eval.py` |
| `DECISIONS.md` | 1-page engineering summary, rate-limit math, and failure analysis |
| `render.yaml` | Render Web Service Blueprint configuration |

---

## Configuration & Rate-Limit Tuning

Copy `.env.example` to `.env` and set `LLM_API_KEY`:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `groq` | Supported: `groq`, `gemini`, `openrouter`, `ollama` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Primary structured-output model |
| `LLM_FALLBACK_MODEL` | `openai/gpt-oss-20b` | Fallback on persistent `429` / `5xx` |
| `LLM_API_KEY` | *(required)* | Provider API key (passed via headers, never query params) |
| `LLM_RPM` | `0` | Adaptive header-driven pacing (`0` = no fixed cap; set positive integer only if an explicit RPM ceiling is desired) |
| `LLM_MAX_CONCURRENCY` | `8` | Max simultaneous in-flight LLM calls per worker; pacer throttles dynamically on `429` or low remaining quota headers |
| `LLM_GLOBAL_BUDGET_S` | `100` | Global deadline before graceful degradation (well below `120s` contract) |
| `MOCK_TOOLS_URL` | `http://localhost:8081` | Set to `http://mock-tools:8081` in Docker Compose |
| `START_LOCAL_MOCK_TOOLS` | `0` | Auto-enabled in `agent/start.sh` when `MOCK_TOOLS_URL` is unset/localhost (single-container Render deploy) |
| `DEMO_RPM` | `15` | Per-IP rate limit applied only to `/api/demo/*` (never `/process`) |

---

## Quick Start & Reproduction

### 1. Docker Compose (Recommended)
```bash
cp .env.example .env   # add your LLM_API_KEY
docker compose up --build
```
- Agent & UI: `http://localhost:8000` (`/`, `/app`, `/health`, `POST /process`)
- Mock Tools: `http://localhost:8081`

### 2. Local Python Setup & Tests
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r agent/requirements.txt -r eval/requirements.txt pytest pytest-asyncio

# Run all 46 tests (27 agent including 200-thread load tests + 19 mock-tools)
pytest -v
pytest mock-tools/tests -v
```

### 3. Reproduce Evaluation (`results.json`)
Start `mock-tools` (port `8081`) and `agent` (port `8000`), then run:
```bash
python eval/make_split.py
python eval/run_split_eval.py --agent http://localhost:8000/process --tools http://localhost:8081
```
Or run the starter-kit scripts directly:
```bash
python eval/run_dev.py --agent http://localhost:8000/process --tools http://localhost:8081 \
  --threads dev/labelled/threads --out eval/outputs
python eval/score.py --outputs eval/outputs --labels dev/labelled/labels --tools http://localhost:8081 --json
```
