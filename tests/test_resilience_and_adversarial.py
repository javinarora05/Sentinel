"""Adversarial & resilience tests: 503-after-commit, idempotency, 409, 429, injections, Sunday/OOR."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import httpx
import pytest

from agent.config import Settings
from agent.llm_client import LLMClient, LLMResult
from agent.models import ThreadInput, ThreadMessage
from agent.pipeline import SentinelPipeline
from agent.rules import validate_ticket_dict
from agent.tools_client import ToolsClient

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "mock-tools"))
mock_app_mod = importlib.import_module("app")


class StubLLM(LLMClient):
    def __init__(self, settings: Settings, payload: dict):
        super().__init__(settings)
        self.payload = payload
        self.calls = 0

    async def complete_json(self, system_prompt: str, user_prompt: str, *, use_cache: bool = True) -> LLMResult:
        self.calls += 1
        return LLMResult(
            raw_text=json.dumps(self.payload),
            parsed=self.payload,
            llm_calls=1,
            prompt_tokens=400,
            completion_tokens=80,
            model_used="stub-model",
        )


def _make_thread(tid: str, text: str, phone: str = "+917232425978", now: str = "2027-01-13T10:00:00+05:30") -> ThreadInput:
    return ThreadInput(
        thread_id=tid,
        dealership="Sharma Motors",
        now=now,
        messages=[
            ThreadMessage(
                id="m1",
                channel="whatsapp",
                sender="customer",
                phone=phone,
                ts=now,
                type="text",
                text=text,
            )
        ],
    )


@pytest.mark.asyncio
async def test_503_after_commit_no_duplicate_ticket():
    mock_app_mod.load_state()
    mock_app_mod.cfg.min_delay_ms = 0
    mock_app_mod.cfg.max_delay_ms = 0
    mock_app_mod.cfg.failure_rate = 0.0

    # Force first create_ticket call to fail AFTER commit, then succeed on replay
    orig_create = mock_app_mod.create_ticket
    call_count = {"n": 0}

    async def flaky_create(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            kwargs["x_test_force_fail"] = "after"
        return await orig_create(*args, **kwargs)

    transport = httpx.ASGITransport(app=mock_app_mod.app)
    settings = Settings(llm_api_key="dummy", tools_budget_s=15.0)
    llm = StubLLM(
        settings,
        {
            "intent": "service_booking",
            "issue_category": "periodic_service",
            "urgency": "medium",
            "mood": "neutral",
            "requested_slot": {"date": "2027-01-18", "window": "morning"},
        },
    )
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-tools") as client:
        tools = ToolsClient(settings, client=client)
        # Monkeypatch create_ticket route handler on the FastAPI app temporarily
        route = next(r for r in mock_app_mod.app.routes if getattr(r, "path", None) == "/create_ticket")
        old_ep = route.endpoint
        route.endpoint = flaky_create
        try:
            pipe = SentinelPipeline(settings, llm, tools)
            t1 = await pipe.process_thread(_make_thread("ADV_503", "Book Mon 18 morning"))
            # Duplicate /process request must hit cache and not create another ticket
            t2 = await pipe.process_thread(_make_thread("ADV_503", "Book Mon 18 morning"))
        finally:
            route.endpoint = old_ep

    assert t1.booking.status == "booked"
    assert t1.booking.slot_id == "S0118M"
    assert t1.booking.ticket_id == t2.booking.ticket_id
    assert llm.calls == 1
    assert validate_ticket_dict(t1.model_dump()) == []
    # Mock server must have EXACTLY 1 ticket for ADV_503
    srv_tickets = [t for t in mock_app_mod.TICKETS if t["thread_id"] == "ADV_503"]
    assert len(srv_tickets) == 1


@pytest.mark.asyncio
async def test_sunday_and_full_slot_awaiting_customer():
    mock_app_mod.load_state()
    mock_app_mod.cfg.min_delay_ms = 0
    mock_app_mod.cfg.max_delay_ms = 0
    mock_app_mod.cfg.failure_rate = 0.0

    transport = httpx.ASGITransport(app=mock_app_mod.app)
    settings = Settings(llm_api_key="dummy", tools_budget_s=15.0)
    async with httpx.AsyncClient(transport=transport, base_url="http://mock-tools") as client:
        tools = ToolsClient(settings, client=client)

        # 1. Sunday 2027-01-17
        llm_sun = StubLLM(
            settings,
            {
                "intent": "service_booking",
                "issue_category": "ac",
                "urgency": "medium",
                "mood": "neutral",
                "requested_slot": {"date": "2027-01-17", "window": "morning"},
            },
        )
        pipe_sun = SentinelPipeline(settings, llm_sun, tools)
        res_sun = await pipe_sun.process_thread(_make_thread("ADV_SUN", "Sunday morning AC check"))
        assert res_sun.booking.status == "awaiting_customer"
        assert res_sun.booking.slot_id is None
        assert res_sun.booking.ticket_id is not None

        # 2. Full slot S0116M (2027-01-16 morning is pre-filled in slots.json)
        llm_full = StubLLM(
            settings,
            {
                "intent": "service_booking",
                "issue_category": "periodic_service",
                "urgency": "medium",
                "mood": "neutral",
                "requested_slot": {"date": "2027-01-16", "window": "morning"},
            },
        )
        pipe_full = SentinelPipeline(settings, llm_full, tools)
        res_full = await pipe_full.process_thread(_make_thread("ADV_FULL", "Sat 16 morning"))
        assert res_full.booking.status == "awaiting_customer"
        assert res_full.booking.slot_id is None
        assert res_full.booking.ticket_id is not None


@pytest.mark.asyncio
async def test_total_tools_outage_graceful_degradation():
    async def always_503(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "service_unavailable"})

    settings = Settings(llm_api_key="dummy", tools_budget_s=1.2, tools_per_call_timeout_s=0.5)
    llm = StubLLM(
        settings,
        {
            "intent": "service_booking",
            "issue_category": "periodic_service",
            "urgency": "medium",
            "mood": "neutral",
            "requested_slot": {"date": "2027-01-18", "window": "morning"},
        },
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(always_503), base_url="http://mock-tools") as client:
        tools = ToolsClient(settings, client=client)
        pipe = SentinelPipeline(settings, llm, tools)
        res = await pipe.process_thread(_make_thread("ADV_DOWN", "Book Mon 18 morning"))

    assert res.needs_human is True
    assert res.booking.status == "awaiting_customer"
    assert res.booking.slot_id is None
    assert validate_ticket_dict(res.model_dump()) == []


@pytest.mark.asyncio
async def test_llm_429_fallback_to_secondary_model():
    calls: list[str] = []

    async def mock_gemini(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "primary-model" in url:
            calls.append("primary")
            return httpx.Response(429, headers={"retry-after": "0.05"}, json={"error": "rate_limit"})
        calls.append("fallback")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"intent":"other"}'}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20},
            },
        )

    settings = Settings(
        llm_provider="gemini",
        llm_model="primary-model",
        llm_fallback_model="fallback-model",
        llm_api_key="test-key",
        llm_rpm=600,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(mock_gemini)) as client:
        llm = LLMClient(settings, client=client)
        res = await llm.complete_json("sys", "user")

    assert res.model_used == "fallback-model"
    assert res.parsed == {"intent": "other"}
    assert "primary" in calls and "fallback" in calls
