"""Resilient async client for Trackaroo mock tools."""
from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

from .config import Settings


@dataclass
class ToolMetrics:
    calls: int = 0
    retries: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class SlotCheckResult:
    status: str  # "available" | "full" | "closed_or_out_of_range" | "unavailable"
    slot_id: Optional[str] = None
    remaining: int = 0


class ToolsClient:
    """Async HTTP client with 503 retry + jitter, idempotency, and total time budget."""

    def __init__(self, settings: Settings, client: Optional[httpx.AsyncClient] = None):
        self.settings = settings
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            base_url=settings.mock_tools_url,
            timeout=httpx.Timeout(settings.tools_per_call_timeout_s),
        )

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def _request_with_retry(
        self,
        method: str,
        path: str,
        metrics: ToolMetrics,
        deadline: float,
        *,
        params: Optional[dict[str, Any]] = None,
        json_body: Optional[dict[str, Any]] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> Optional[httpx.Response]:
        backoff = 0.35
        attempt = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.2:
                metrics.errors.append(f"{method} {path}: budget_exhausted")
                return None
            attempt += 1
            metrics.calls += 1
            try:
                resp = await self.client.request(
                    method,
                    path,
                    params=params,
                    json=json_body,
                    headers=headers,
                    timeout=min(self.settings.tools_per_call_timeout_s, remaining),
                )
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                metrics.errors.append(f"{method} {path}: {type(exc).__name__}")
                if attempt >= 5 or (deadline - time.monotonic()) <= 0.4:
                    return None
                metrics.retries += 1
                await asyncio.sleep(min(backoff + random.uniform(0.05, 0.25), max(0.0, deadline - time.monotonic() - 0.1)))
                backoff = min(backoff * 1.8, 3.0)
                continue

            if resp.status_code == 503:
                if attempt >= 6 or (deadline - time.monotonic()) <= 0.4:
                    metrics.errors.append(f"{method} {path}: HTTP 503 exhausted")
                    return resp
                metrics.retries += 1
                sleep_s = min(backoff + random.uniform(0.05, 0.3), max(0.0, deadline - time.monotonic() - 0.1))
                await asyncio.sleep(sleep_s)
                backoff = min(backoff * 1.8, 3.5)
                continue

            return resp

    async def lookup_customer(
        self,
        phones: list[str],
        reg_numbers: list[str],
        names: list[str],
        metrics: ToolMetrics,
        deadline: float,
    ) -> Optional[dict[str, Any]]:
        """Parallel lookup across all customer phones, falling back to reg_number and name."""
        if phones:
            tasks = [
                self._request_with_retry("GET", "/customer_lookup", metrics, deadline, params={"phone": p})
                for p in phones
            ]
            responses = await asyncio.gather(*tasks)
            for resp in responses:
                if resp is not None and resp.status_code == 200:
                    return resp.json()

        for reg in reg_numbers:
            resp = await self._request_with_retry(
                "GET", "/customer_lookup", metrics, deadline, params={"reg_number": reg}
            )
            if resp is not None and resp.status_code == 200:
                return resp.json()

        for name in names:
            resp = await self._request_with_retry(
                "GET", "/customer_lookup", metrics, deadline, params={"name": name}
            )
            if resp is not None and resp.status_code == 200:
                matches = resp.json().get("matches", [])
                if len(matches) == 1:
                    return matches[0]
        return None

    async def check_slot(
        self,
        date_str: str,
        window: str,
        metrics: ToolMetrics,
        deadline: float,
    ) -> SlotCheckResult:
        resp = await self._request_with_retry(
            "GET",
            "/slot_availability",
            metrics,
            deadline,
            params={"date": date_str, "window": window},
        )
        if resp is None or resp.status_code == 503:
            return SlotCheckResult(status="unavailable")
        if resp.status_code in (400, 404):
            return SlotCheckResult(status="closed_or_out_of_range")
        if resp.status_code == 200:
            data = resp.json()
            if data.get("available"):
                return SlotCheckResult(
                    status="available",
                    slot_id=data.get("slot_id"),
                    remaining=int(data.get("remaining", 0)),
                )
            return SlotCheckResult(status="full", slot_id=data.get("slot_id"), remaining=0)
        return SlotCheckResult(status="unavailable")

    async def create_ticket(
        self,
        *,
        thread_id: str,
        customer_id: Optional[str],
        intent: str,
        slot_id: Optional[str],
        summary: str,
        escalate: bool,
        metrics: ToolMetrics,
        deadline: float,
    ) -> tuple[Optional[str], Optional[str], str]:
        """Create exactly one ticket with Idempotency-Key.

        Returns (ticket_id, booked_slot_id, outcome) where outcome is
        'booked' | 'open' | 'slot_full' | 'failed'.
        """
        payload = {
            "thread_id": thread_id,
            "customer_id": customer_id,
            "intent": intent,
            "slot_id": slot_id,
            "summary": summary[:400],
            "escalate": escalate,
        }
        idem_key = f"sentinel-{thread_id}"
        resp = await self._request_with_retry(
            "POST",
            "/create_ticket",
            metrics,
            deadline,
            json_body=payload,
            headers={"Idempotency-Key": idem_key},
        )
        if resp is not None and resp.status_code == 200:
            data = resp.json()
            return data.get("ticket_id"), data.get("slot_id"), ("booked" if data.get("slot_id") else "open")

        if resp is not None and resp.status_code == 409 and slot_id is not None:
            # Slot filled between check and book; still create the thread's 1 required ticket without a slot.
            payload["slot_id"] = None
            resp2 = await self._request_with_retry(
                "POST",
                "/create_ticket",
                metrics,
                deadline,
                json_body=payload,
                headers={"Idempotency-Key": f"{idem_key}-noslot"},
            )
            if resp2 is not None and resp2.status_code == 200:
                data2 = resp2.json()
                return data2.get("ticket_id"), None, "slot_full"
            return None, None, "slot_full"

        return None, None, "failed"
