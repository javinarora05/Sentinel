"""Unified async LLM client for Gemini, Groq, OpenRouter, and Ollama free tiers."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from .config import Settings


class BudgetExhaustedError(RuntimeError):
    """Raised when remaining global request budget cannot accommodate waiting/retrying."""


@dataclass
class LLMResult:
    raw_text: str
    parsed: Optional[dict[str, Any]]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    model_used: str
    cached: bool = False


class TokenBucket:
    """Queue-aware async token-bucket rate limiter for RPM control."""

    def __init__(self, rpm: int):
        self.rpm = max(1, rpm)
        self.interval = 60.0 / self.rpm
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self, deadline: Optional[float] = None) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            if deadline is not None and (now + wait) >= (deadline - 1.0):
                raise BudgetExhaustedError(
                    f"Projected token-bucket wait ({wait:.1f}s) exceeds remaining global budget"
                )
            if wait > 0:
                self._next_allowed = self._next_allowed + self.interval
            else:
                self._next_allowed = now + self.interval
        if wait > 0:
            await asyncio.sleep(wait)


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
        return None


class LLMClient:
    """Provider-agnostic LLM client with queue-aware rate limiting, 429 backoff, fallback, and caching."""

    def __init__(self, settings: Settings, client: Optional[httpx.AsyncClient] = None):
        self.settings = settings
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=httpx.Timeout(settings.llm_timeout_s))
        self._bucket = TokenBucket(settings.llm_rpm)
        self._sem = asyncio.Semaphore(settings.llm_max_concurrency)
        self._cache: dict[str, LLMResult] = {}

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        use_cache: bool = True,
        deadline: Optional[float] = None,
    ) -> LLMResult:
        if deadline is None:
            deadline = time.monotonic() + self.settings.llm_global_budget_s

        cache_key = hashlib.sha256(
            f"{self.settings.llm_provider}:{self.settings.llm_model}:{system_prompt}\n---\n{user_prompt}".encode("utf-8")
        ).hexdigest()
        if use_cache and cache_key in self._cache:
            hit = self._cache[cache_key]
            return LLMResult(
                raw_text=hit.raw_text,
                parsed=hit.parsed,
                llm_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
                model_used=hit.model_used,
                cached=True,
            )

        models_to_try = [self.settings.llm_model]
        if self.settings.llm_fallback_model and self.settings.llm_fallback_model != self.settings.llm_model:
            models_to_try.append(self.settings.llm_fallback_model)

        total_calls = 0
        total_prompt = 0
        total_completion = 0
        last_err: Optional[Exception] = None

        for m_idx, model in enumerate(models_to_try):
            has_fallback = m_idx < len(models_to_try) - 1
            max_attempts = 2 if has_fallback else 3
            for attempt in range(max_attempts):
                if time.monotonic() >= deadline - 0.5:
                    raise BudgetExhaustedError(f"Global LLM deadline exceeded before {model}")

                await self._bucket.acquire(deadline=deadline)

                sleep_after: float = 0.0
                switch_model = False
                try:
                    async with self._sem:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.5:
                            raise BudgetExhaustedError("Global LLM deadline exceeded inside semaphore")
                        total_calls += 1
                        raw, pt, ct = await self._call_provider(model, system_prompt, user_prompt)
                        total_prompt += pt
                        total_completion += ct
                        parsed = _extract_json(raw)
                        res = LLMResult(
                            raw_text=raw,
                            parsed=parsed,
                            llm_calls=total_calls,
                            prompt_tokens=total_prompt,
                            completion_tokens=total_completion,
                            model_used=model,
                            cached=False,
                        )
                        if use_cache and parsed is not None:
                            self._cache[cache_key] = res
                        return res
                except _RateLimitError as exc:
                    last_err = exc
                    wait_s = exc.retry_after if exc.retry_after is not None else (1.5 * (2**attempt) + random.uniform(0.1, 0.4))
                    remaining = deadline - time.monotonic()
                    if has_fallback and (attempt >= 1 or wait_s > min(8.0, remaining - 2.0)):
                        # Try fallback model right away instead of burning budget waiting on primary
                        switch_model = True
                    elif wait_s >= remaining - 1.0:
                        raise BudgetExhaustedError(f"429 backoff ({wait_s:.1f}s) exceeds remaining budget") from exc
                    else:
                        sleep_after = min(wait_s, 15.0)
                except BudgetExhaustedError:
                    raise
                except Exception as exc:
                    last_err = exc
                    if has_fallback and attempt >= 1:
                        switch_model = True
                    elif attempt < max_attempts - 1:
                        sleep_after = min(1.0 + random.uniform(0.1, 0.4), max(0.0, deadline - time.monotonic() - 1.0))

                # Sleep OUTSIDE semaphore so other concurrent threads are never blocked
                if sleep_after > 0:
                    await asyncio.sleep(sleep_after)
                if switch_model:
                    break

        raise RuntimeError(f"LLM call failed after retries/fallback: {last_err}")

    async def _call_provider(self, model: str, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        provider = self.settings.llm_provider
        if provider == "gemini":
            return await self._call_gemini(model, system_prompt, user_prompt)
        if provider in ("groq", "openrouter"):
            return await self._call_openai_compat(provider, model, system_prompt, user_prompt)
        if provider == "ollama":
            return await self._call_ollama(model, system_prompt, user_prompt)
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    async def _call_gemini(self, model: str, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        if not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is not set for gemini provider")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        }
        if "2.5" in model:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        resp = await self.client.post(
            url,
            headers={"x-goog-api-key": self.settings.llm_api_key},
            json=body,
        )
        if resp.status_code == 429:
            ra = _parse_retry_after(resp.headers.get("retry-after"))
            raise _RateLimitError("Gemini 429", ra)
        if resp.status_code >= 500:
            raise RuntimeError(f"Gemini {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {json.dumps(data)[:200]}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        usage = data.get("usageMetadata", {})
        pt = int(usage.get("promptTokenCount", 0))
        ct = int(usage.get("candidatesTokenCount", 0))
        return text, pt, ct

    async def _call_openai_compat(
        self, provider: str, model: str, system_prompt: str, user_prompt: str
    ) -> tuple[str, int, int]:
        if not self.settings.llm_api_key:
            raise ValueError(f"LLM_API_KEY is not set for {provider} provider")
        base_url = (
            "https://api.groq.com/openai/v1/chat/completions"
            if provider == "groq"
            else "https://openrouter.ai/api/v1/chat/completions"
        )
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if provider == "groq" and "gpt-oss" in model:
            body["reasoning_effort"] = "low"
        resp = await self.client.post(base_url, headers=headers, json=body)
        if resp.status_code == 429:
            ra = _parse_retry_after(resp.headers.get("retry-after"))
            raise _RateLimitError(f"{provider} 429", ra)
        if resp.status_code >= 500:
            raise RuntimeError(f"{provider} {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        return text, pt, ct

    async def _call_ollama(self, model: str, system_prompt: str, user_prompt: str) -> tuple[str, int, int]:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        body = {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await self.client.post(f"{base}/api/chat", json=body)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("message", {}).get("content", "")
        pt = int(data.get("prompt_eval_count", 0))
        ct = int(data.get("eval_count", 0))
        return text, pt, ct


class _RateLimitError(Exception):
    def __init__(self, msg: str, retry_after: Optional[float]):
        super().__init__(msg)
        self.retry_after = retry_after


def _parse_retry_after(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None
