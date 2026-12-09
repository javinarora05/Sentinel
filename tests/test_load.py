"""Concurrency & adaptive rate-limit load tests (200-thread permissive + 50-thread strict)."""
from __future__ import annotations

import asyncio
import importlib
import json
import sys
import time
from pathlib import Path

import httpx
import pytest

from agent.config import Settings
from agent.llm_client import AdaptiveModelPacer, LLMClient, parse_duration_seconds
from agent.models import ThreadInput, ThreadMessage
from agent.pipeline import SentinelPipeline
from agent.rules import validate_ticket_dict
from agent.tools_client import ToolsClient

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "mock-tools"))
mock_app_mod = importlib.import_module("app")


def _make_thread(idx: int) -> ThreadInput:
    return ThreadInput(
        thread_id=f"LOAD_{idx:03d}",
        dealership="Sharma Motors Service",
        now="2027-01-13T10:00:00+05:30",
        messages=[
            ThreadMessage(
                id="m1",
                channel="whatsapp",
                sender="customer",
                phone="+917232425978",
                ts="2027-01-13T10:00:00+05:30",
                type="text",
                text=f"Please book periodic service #{idx} for my Seltos on 2027-01-18 morning.",
            )
        ],
    )


def test_parse_duration_seconds():
    assert abs(parse_duration_seconds("1m26.4s") - 86.4) < 1e-6
    assert abs(parse_duration_seconds("577ms") - 0.577) < 1e-6
    assert abs(parse_duration_seconds("3.135s") - 3.135) < 1e-6
    assert abs(parse_duration_seconds("12") - 12.0) < 1e-6
    assert parse_duration_seconds(None) is None


@pytest.mark.asyncio
async def test_adaptive_pacer_routes_to_fallback_on_low_token_header():
    pacer = AdaptiveModelPacer(min_token_headroom=2200)
    await pacer.on_success(
        "primary-m",
        {
            "x-ratelimit-remaining-requests": "900",
            "x-ratelimit-remaining-tokens": "900",
            "x-ratelimit-reset-tokens": "5s",
        },
    )
    # Tight deadline (10s) -> routes immediately to fallback instead of risking budget
    ready_tight = await pacer.acquire("primary-m", deadline=time.monotonic() + 10.0, has_fallback=True)
    assert ready_tight is False
    # Generous deadline (60s) with short 0.1s reset -> waits briefly on stronger primary
    await pacer.on_success(
        "short-m",
        {
            "x-ratelimit-remaining-requests": "900",
            "x-ratelimit-remaining-tokens": "900",
            "x-ratelimit-reset-tokens": "0.1s",
        },
    )
    ready_short = await pacer.acquire("short-m", deadline=time.monotonic() + 60.0, has_fallback=True)
    assert ready_short is True


@pytest.mark.asyncio
async def test_load_200_simultaneous_threads_permissive_provider():
    mock_app_mod.load_state()
    mock_app_mod.cfg.min_delay_ms = 0
    mock_app_mod.cfg.max_delay_ms = 0
    mock_app_mod.cfg.failure_rate = 0.0

    async def permissive_groq(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.005)
        payload = {
            "intent": "service_booking",
            "vehicle_reg_number": "KA05RY5217",
            "vehicle_model": "Kia Seltos",
            "issue_category": "periodic_service",
            "urgency": "medium",
            "mood": "neutral",
            "requested_slot": None,
            "needs_human": False,
        }
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining-requests": "5000",
                "x-ratelimit-remaining-tokens": "500000",
                "x-ratelimit-reset-tokens": "1s",
            },
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 120},
            },
        )

    settings = Settings(
        llm_provider="groq",
        llm_model="openai/gpt-oss-120b",
        llm_fallback_model="openai/gpt-oss-20b",
        llm_api_key="dummy-key",
        llm_rpm=0,
        llm_max_concurrency=8,
        llm_global_budget_s=100.0,
        tools_budget_s=30.0,
    )
    mock_transport = httpx.ASGITransport(app=mock_app_mod.app)
    async with httpx.AsyncClient(transport=httpx.MockTransport(permissive_groq)) as llm_http, \
            httpx.AsyncClient(transport=mock_transport, base_url="http://mock-tools") as tools_http:
        llm = LLMClient(settings, client=llm_http)
        tools = ToolsClient(settings, client=tools_http)
        pipe = SentinelPipeline(settings, llm, tools)
        threads = [_make_thread(i) for i in range(200)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*(pipe.process_thread(th) for th in threads))
        elapsed = time.perf_counter() - t0

    assert len(results) == 200
    assert all(r.needs_human is False for r in results), "No thread should degrade under a permissive provider"
    assert all(r.usage.llm_calls == 1 for r in results)
    assert all(validate_ticket_dict(r.model_dump()) == [] for r in results)
    assert len(mock_app_mod.TICKETS) == 200
    assert len({t["thread_id"] for t in mock_app_mod.TICKETS}) == 200
    assert elapsed < 10.0


@pytest.mark.asyncio
async def test_load_50_simultaneous_threads_strict_provider_uses_fallback_then_degrades():
    mock_app_mod.load_state()
    mock_app_mod.cfg.min_delay_ms = 0
    mock_app_mod.cfg.max_delay_ms = 0
    mock_app_mod.cfg.failure_rate = 0.0

    counts = {"primary": 0, "fallback": 0}
    lock = asyncio.Lock()

    async def strict_groq(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        async with lock:
            if model == "openai/gpt-oss-120b":
                counts["primary"] += 1
                if counts["primary"] > 5:
                    return httpx.Response(
                        429,
                        headers={"retry-after": "6.0", "x-ratelimit-reset-tokens": "6.0s"},
                        json={"error": "rate_limit"},
                    )
            else:
                counts["fallback"] += 1
                if counts["fallback"] > 12:
                    return httpx.Response(
                        429,
                        headers={"retry-after": "6.0", "x-ratelimit-reset-tokens": "6.0s"},
                        json={"error": "rate_limit"},
                    )
        payload = {
            "intent": "service_booking",
            "vehicle_reg_number": "KA05RY5217",
            "vehicle_model": "Kia Seltos",
            "issue_category": "periodic_service",
            "urgency": "medium",
            "mood": "neutral",
            "requested_slot": None,
            "needs_human": False,
        }
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-remaining-requests": "900",
                "x-ratelimit-remaining-tokens": "6000",
                "x-ratelimit-reset-tokens": "1s",
            },
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 120},
            },
        )

    settings = Settings(
        llm_provider="groq",
        llm_model="openai/gpt-oss-120b",
        llm_fallback_model="openai/gpt-oss-20b",
        llm_api_key="dummy-key",
        llm_rpm=0,
        llm_max_concurrency=8,
        llm_global_budget_s=1.2,
        tools_budget_s=30.0,
    )
    mock_transport = httpx.ASGITransport(app=mock_app_mod.app)
    async with httpx.AsyncClient(transport=httpx.MockTransport(strict_groq)) as llm_http, \
            httpx.AsyncClient(transport=mock_transport, base_url="http://mock-tools") as tools_http:
        llm = LLMClient(settings, client=llm_http)
        tools = ToolsClient(settings, client=tools_http)
        pipe = SentinelPipeline(settings, llm, tools)
        threads = [_make_thread(i) for i in range(50)]
        t0 = time.perf_counter()
        results = await asyncio.gather(*(pipe.process_thread(th) for th in threads))
        elapsed = time.perf_counter() - t0

    llm_ok = [r for r in results if not r.needs_human]
    degraded = [r for r in results if r.needs_human]

    # Both primary (5) and fallback (12) served LLM answers before regex fallback kicked in
    assert len(llm_ok) == 17
    assert len(degraded) == 33
    assert all(r.intent == "service_booking" for r in degraded)
    assert all(validate_ticket_dict(r.model_dump()) == [] for r in results)
    assert len(mock_app_mod.TICKETS) == 50
    assert len({t["thread_id"] for t in mock_app_mod.TICKETS}) == 50
    assert elapsed < 5.0
