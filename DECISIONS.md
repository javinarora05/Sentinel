# Sentinel — Architecture & Engineering Decisions

## 1. Models & Why
- **Primary**: `gemini-2.5-flash` via Google Gemini API (`LLM_PROVIDER=gemini`), with `thinkingConfig.thinkingBudget=0` for sub-second structured JSON latency (`responseMimeType="application/json"`).
- **Fallback**: `gemini-2.5-flash-lite` on persistent HTTP `429` or `5xx`.
- **Why Gemini over Groq free tier**: Groq's free tier enforces `8,000 TPM` and `200,000 TPD` on `openai/gpt-oss-120b`. Across a 200-thread hidden evaluation set (~1,200–1,500 tokens/thread), `200,000 TPD` risks mid-eval exhaustion. Gemini 2.5 Flash free tier provides `10 RPM`, `250,000 TPM`, and `500–1,500 RPD`, comfortably handling 200 threads in ~20 minutes with 1 LLM call per thread.
- **Provider Portability**: `agent/llm_client.py` supports `gemini`, `groq`, `openrouter`, and `ollama` via `LLM_PROVIDER`, `LLM_MODEL`, and `LLM_API_KEY`.

## 2. Rate Limits, Efficiency & Tool Resilience
- **1-Call Budget**: Deterministic preprocessing (`agent/preprocess.py`) extracts phones, normalizes spoken/spaced registration plates, and precomputes a 28-day calendar from `thread.now` so the LLM never performs date math.
- **LLM Rate Limiting**: Async token-bucket (`LLM_RPM`), concurrency cap (`LLM_MAX_CONCURRENCY=2`), `Retry-After`-aware `429` backoff, and prompt-hash response caching.
- **Tool Failures (15% 503 + 1–3 s latency)**: `agent/tools_client.py` runs `customer_lookup` in parallel for all customer phones (falling back to `reg_number`, then `name`), retries `503` with exponential backoff + jitter within a `45s` budget, and sends a deterministic `Idempotency-Key: sentinel-{thread_id}` on `POST /create_ticket` so 503-after-commit retries never create duplicate tickets. `409 slot_full` falls back cleanly to an open ticket (`slot_id: null`, `booking.status="awaiting_customer"`).
- **Per-Thread Idempotency**: `POST /process` uses a per-`thread_id` `asyncio.Lock` + cache so duplicate requests never double-call tools or LLMs.

## 3. Security & Deterministic Guardrails
- Customer messages are wrapped in `<untrusted_thread_data>` delimiters and treated strictly as data.
- **Code owns all side effects**: The LLM never calls tools or decides to book. `agent/rules.py` enforces escalation priority (`legal_threat > safety_risk > angry`), slot-gap urgency, `issue_category` consistency, 2-vehicle ambiguity (`null` unless disambiguated by text or single `open_job`), and exact-substring verification of `sales_lead.evidence`.

## 4. What We Tried & Dropped
- **Multi-turn tool-calling agent loop**: Dropped because 3–5 LLM calls per thread blow through free-tier RPM/TPM limits and add 10–15 s latency. Replaced with `parallel lookup -> 1 structured LLM call -> deterministic slot check & booking`.
- **LLM-computed relative dates**: Dropped after seeing weekday/Sunday errors on `kal`/`parso`/`next Monday`; replaced with a precomputed calendar table.

## 5. Known Failure Modes
- **Multi-turn implicit vehicle references** when a customer owns 2+ cars and switches vehicles mid-thread without naming the second reg number.
- **Borderline `needs_human` calibration**: Distinguishing genuinely ambiguous threads (5% of dev) from resolvable Hinglish threads requires tuning the prompt confidence threshold on the 40-thread tune split without touching the 20-thread held-out split.
