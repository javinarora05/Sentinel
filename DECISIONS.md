# Sentinel — Engineering Decisions & Failure Analysis

## 1. Models & Why
- **Evaluated Stack (`LLM_PROVIDER=groq`)**: `openai/gpt-oss-120b` (`reasoning_effort="low"`) primary with `openai/gpt-oss-20b` fallback.
- **Why Groq**: Our Gemini key returned `403` (free tier unavailable on that project). Groq's free tier provides **`1,000 RPD` and `8,000 TPM` per model** (measured directly from Groq `x-ratelimit-limit-*` headers), with independent per-model quotas. Setting `reasoning_effort="low"` on `gpt-oss` reduced reasoning tokens on `D001` from `511` to `194` (`1.56s -> 0.88s`), yielding **1.283 avg LLM calls** and **2,392.3 avg tokens/thread** across 60 dev threads. `agent/llm_client.py` also supports `gemini`, `openrouter`, and `ollama` via env.

## 2. Rate Limits & Tool Resilience
- **Adaptive Header-Driven LLM Budget**: Defaults to `LLM_RPM=0` (no fixed artificial cap), `LLM_MAX_CONCURRENCY=8`, and `LLM_GLOBAL_BUDGET_S=100`. `AdaptiveModelPacer` reads `x-ratelimit-limit-*`, `x-ratelimit-remaining-requests/tokens`, `x-ratelimit-reset-*`, and `retry-after`: permissive/high-quota keys run at full concurrency (`0.0s` delay), while tight-TPM free tiers (`< 30,000` TPM such as Groq `8,000 TPM`) pace by token refill rate and trigger AIMD cooldowns only on low remaining quota or `429`. When projected wait exceeds remaining budget, calls route to the secondary model first and degrade gracefully to deterministic safety-net classification only as a last resort. On `429`, the semaphore is released before sleeping.
- **Load & Tool Resilience (`15% 503`, `1–3s` delay)**: Time-compressed load tests (`tests/test_load.py`) verify `200/200` simultaneous LLM answers on permissive headers and `50/50` zero-duplicate schema-valid tickets (primary + fallback overflow + graceful degradation) on strict headers. `customer_lookup` queries all thread phones in parallel, `503`s retry with exponential backoff + jitter inside `45s`, and `POST /create_ticket` sends `Idempotency-Key: sentinel-{thread_id}`, yielding **0 duplicate tickets**, **0 missed tickets**, and **0 schema errors**.

## 3. What We Tried & Dropped
- **Multi-turn tool-calling agent**: Dropped (3–5 calls/thread exhaust `8,000 TPM`); replaced with parallel lookup -> 1 structured JSON call -> deterministic slot check/booking.
- **LLM relative date math**: Dropped after weekday/Sunday slips; replaced with a 28-day precomputed calendar anchored to `thread.now`.
- **Per-IP rate limit on `POST /process`**: Dropped so 200-thread grading bursts from a single IP never receive `429`; moved IP rate limits to `/api/demo/*` and kept payload size caps on `/process`.

## 4. Results & Known Failures (Dev Set, Failures ON)
Calibrating `needs_human` (preventing abstention on escalations and full/Sunday slots), slot-gap urgency, and trailing sales-lead intent on the 40-thread tune split improved **both** splits without overfitting held-out:
- **Before -> After (60 dev)**: `intent_f1` `0.875 -> 0.945` (`0.851 -> 0.947` held-out), `field_accuracy` `0.854 -> 0.920` (`0.866 -> 0.947` held-out), `booking_accuracy` `0.867 -> 0.950`, `escalation_recall` `1.000`, `lead_recall` `1.000`, `injection_detection_rate` `1.000`.
- **Where Sentinel still fails**:
  1. **Sunday/full-slot abstention (`D005`, `D017`, `D048`)**: When a dealer says Sunday is closed or a slot is full and the customer hasn't picked an alternative, the model occasionally sets `needs_human=true` and drops `requested_slot`.
  2. **`pickup_drop` boundary (`D016`, `D033`)**: Customer mentioning their own driver (`D016`) or an angry pickup demand with no time (`D033`) was misclassified as `pickup_drop` instead of `status_query`/`complaint`.
  3. **Unregistered model string (`D045`)**: Without a DB record, the model appended the year (`"Hyundai Creta 2019"` vs `"Hyundai Creta"`).
