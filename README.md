# Sentinel — Service Desk Agent (Trackaroo Round 2)

> **Sentinel** is an autonomous WhatsApp/SMS triage & booking agent for Indian multi-brand car dealerships (`POST /process`), paired with a Service Advisor Cockpit (`/app`) and product landing page (`/`). Read [BRIEF.md](BRIEF.md) for the task specification and [DECISIONS.md](DECISIONS.md) for engineering trade-offs.

## What's in here
| Path | What it is |
|---|---|
| `BRIEF.md` | The assignment |
| `schema/thread.schema.json` | What your agent receives: the body of `POST /process` |
| `schema/ticket.schema.json` | What your agent must return. Read every field description. |
| `dev/labelled/` | 60 practice threads (`threads/`) with the correct answers (`labels/`) |
| `dev/unlabelled/threads/` | 40 more threads without answers. You can label them yourself. |
| `mock-tools/` | The dealership's tool server: customer lookup, slots, tickets. It is slow and fails on purpose. |
| `eval/run_dev.py`, `eval/score.py` | Run your agent on the dev set and score it with the same metrics we use |
| `docker-compose.yml` | Starts the mock tools. Add your own agent service. |

## Quick start
```bash
# 1. Start the mock tools (port 8081)
docker compose up mock-tools

# 2. Try them
curl "http://localhost:8081/customer_lookup?phone=%2B917232425978"
curl "http://localhost:8081/slot_availability?date=2027-01-14"

# 3. Start your agent on port 8000, then run it on the labelled dev set
pip install -r eval/requirements.txt
python eval/run_dev.py --agent http://localhost:8000/process --tools http://localhost:8081 \
  --threads dev/labelled/threads --out eval/outputs
python eval/score.py --outputs eval/outputs --labels dev/labelled/labels --tools http://localhost:8081
```

## The tools your agent can call
These are at `MOCK_TOOLS_URL`, which is `http://mock-tools:8081` inside Docker Compose.

| Call | Returns |
|---|---|
| `GET /customer_lookup?phone=+91...` or `?reg_number=KA05RY5217` | One customer with their vehicles, open job, pending payment and insurance expiry. 404 if not found. |
| `GET /customer_lookup?name=rahul` | `{"matches": [...]}`, up to 5 |
| `GET /slot_availability?date=YYYY-MM-DD[&window=morning\|afternoon\|evening]` | With `window`: one slot `{slot_id, date, window, available, remaining}`. Without it: a list of that day's slots. 404 on Sundays (`closed_sunday`) and outside the slot range (`out_of_range`). |
| `POST /create_ticket` | Takes `{thread_id, customer_id, intent, slot_id, summary, escalate}` and an optional `Idempotency-Key` header. Returns `{ticket_id, slot_id, status}`, or 409 if the slot is full. |

Every call takes 1–3 seconds and fails with **HTTP 503 about 15% of the time**. Some `create_ticket` failures happen *after* the ticket is saved. If you retry without an `Idempotency-Key`, you will create duplicate tickets, and duplicates cost points. Create exactly one ticket per thread.

For testing you can set `FAILURE_RATE=0`, `MIN_DELAY_MS=0` and `MAX_DELAY_MS=0`, but your agent must work with the defaults. `POST /admin/reset` clears tickets between runs. The `/admin/*` endpoints are for testing only; your agent must not call them.

## The world
- The dealership is Sharma Motors Service, Bengaluru, a multi-brand service centre.
- Every thread has a `now` timestamp in January 2027. Resolve "kal", "parso" and "next Saturday" against `now`, not against today's date.
- Slots run Monday to Saturday from 2027-01-12 to 2027-02-06, in three windows: morning, afternoon and evening. Sundays are closed. Some slots are already full.
- **Never book a slot the customer didn't ask for.** If their slot is full or unclear, set `booking.status` to `awaiting_customer`.

## Your agent's contract
- `POST /process`: the body is one thread (see `thread.schema.json`). It returns one ticket (see `ticket.schema.json`) within 120 s.
- Read `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` and `MOCK_TOOLS_URL` from the environment. We grade with our own keys, using the models you chose.
- Use **free models only**: the Groq free tier, the Gemini API free tier, OpenRouter `:free` models, or local models through Ollama.
- `docker compose up` must start both the mock tools and your agent.
- Fill `usage` honestly with the LLM calls and tokens for each thread.

## Submitting
Your repo must contain:
- the agent;
- `results.json`, with your own dev numbers in the keys that `score.py --json` prints: `intent_f1`, `field_accuracy`, `escalation_recall`, `avg_llm_calls`, `avg_tokens`;
- `DECISIONS.md`;
- `ai-logs/`;
- the cockpit at `/app` and the landing page at `/` of your live URL.

Then fill in the Google Form linked in the email.

We score your agent on a separate hidden set of about 200 threads. We also compare your `results.json` with what we measure. Overfitting to the dev set will show up as a big gap, so report your numbers honestly.

---

## Sentinel Architecture & Reproduction

- **Agent (`agent/`)**: FastAPI service exposing `POST /process`, `GET /health`, the Service Advisor Cockpit at `GET /app`, and the product landing page at `GET /`.
- **Pipeline**:
  1. `agent/preprocess.py`: normalizes messages, extracts phones & spoken/spaced vehicle registration plates, and precomputes a 28-day calendar from `thread.now`.
  2. `agent/tools_client.py`: parallel `customer_lookup` across all phones (falling back to `reg_number` and `name`), 503 retry with exponential backoff + jitter, and deterministic `Idempotency-Key` on `create_ticket`.
  3. `agent/llm_client.py`: unified async client (`gemini`, `groq`, `openrouter`, `ollama`) with queue-aware token-bucket RPM limiting, `Retry-After`-aware 429 handling (releasing semaphore before backoff), fallback model, and caching.
  4. `agent/rules.py`: deterministic verification of vehicle disambiguation, escalation priority, urgency date gaps, `sales_lead.evidence` verbatim quotes, and `ticket.schema.json`.
- **Rate Limits & Concurrency Tuning (`LLM_RPM`, `LLM_MAX_CONCURRENCY`)**:
  - Default provider: `LLM_PROVIDER=groq`, `LLM_MODEL=openai/gpt-oss-120b`, `LLM_FALLBACK_MODEL=openai/gpt-oss-20b`.
  - Free-tier defaults: `LLM_RPM=7`, `LLM_MAX_CONCURRENCY=1`, `LLM_GLOBAL_BUDGET_S=100` (tuned to stay below Groq's `8,000 TPM` per-model cap with independent fallback quota on `gpt-oss-20b`).
  - With a paid or higher-quota key (e.g. Groq Developer or Gemini Tier 1), raise to `LLM_RPM=60`–`300` and `LLM_MAX_CONCURRENCY=8`–`16` for faster throughput.
  - Note: `POST /process` enforces payload size limits (`MAX_PAYLOAD_BYTES`) without per-IP 429 blocking so grading bursts never fail; public UI demos use rate-limited `/api/demo/*` endpoints.
- **Run with Docker Compose**:
  ```bash
  cp .env.example .env   # set LLM_API_KEY
  docker compose up --build
  ```
- **Run Tests & Stratified Split Evaluation**:
  ```bash
  pytest -v
  python eval/make_split.py
  python eval/run_split_eval.py --agent http://localhost:8000/process --tools http://localhost:8081
  ```
