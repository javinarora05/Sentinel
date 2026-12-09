"""FastAPI entrypoint for Sentinel Service Desk Agent, Cockpit (/app), and Landing Page (/)."""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .config import get_settings
from .llm_client import LLMClient
from .models import (
    BookingOut,
    EscalationOut,
    SalesLeadOut,
    ThreadInput,
    TicketOut,
    UsageOut,
    VehicleOut,
)
from .pipeline import SentinelPipeline
from .tools_client import ToolsClient

logging.basicConfig(level=logging.INFO, format="%(message)s")

_STATIC_DIR = Path(__file__).parent / "static"
_REPO_ROOT = Path(__file__).resolve().parent.parent


class SimpleRateLimiter:
    def __init__(self, rpm: int):
        self.rpm = max(1, rpm)
        self.hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits.setdefault(key, deque())
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= self.rpm:
            return False
        q.append(now)
        return True


def create_app() -> FastAPI:
    settings = get_settings()
    llm = LLMClient(settings)
    tools = ToolsClient(settings)
    pipeline = SentinelPipeline(settings, llm, tools)
    limiter = SimpleRateLimiter(settings.public_rpm)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await llm.close()
        await tools.close()

    app = FastAPI(title="Sentinel Service Desk Agent", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.settings = settings

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "product": "Sentinel",
            "provider": settings.llm_provider,
            "model": settings.llm_model,
        }

    @app.post("/process", response_model=TicketOut)
    async def process_thread(request: Request):
        raw_body = await request.body()
        if len(raw_body) > settings.max_payload_bytes:
            raise HTTPException(status_code=413, detail="Payload too large")

        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

        try:
            payload = json.loads(raw_body)
            thread = ThreadInput.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid thread payload: {exc}")

        try:
            return await pipeline.process_thread(thread)
        except Exception:
            # Never return 500 on valid thread input; return schema-valid fallback
            fallback = TicketOut(
                thread_id=thread.thread_id,
                customer_id=None,
                intent="other",
                vehicle=VehicleOut(model=None, reg_number=None),
                issue_category="none",
                urgency="medium",
                mood="neutral",
                requested_slot=None,
                booking=BookingOut(status="not_needed", slot_id=None, ticket_id=None),
                escalation=EscalationOut(escalate=False, reason="none"),
                sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
                injection_detected=False,
                needs_human=True,
                usage=UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0),
            )
            return JSONResponse(content=fallback.model_dump(), status_code=200)

    @app.get("/api/tickets")
    async def list_tickets():
        return {"tickets": [asdict(r) for r in pipeline.list_records()]}

    @app.post("/api/tickets/{thread_id}/approve")
    async def approve_ticket(thread_id: str, body: Optional[dict[str, Any]] = None):
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Ticket not found")
        if body:
            for k in ("intent", "urgency", "mood", "issue_category", "needs_human"):
                if k in body:
                    rec.ticket[k] = body[k]
        rec.advisor_status = "approved"
        return {"status": "approved", "record": asdict(rec)}

    @app.post("/api/tickets/{thread_id}/handover")
    async def handover_ticket(thread_id: str):
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Ticket not found")
        rec.ticket["needs_human"] = True
        rec.advisor_status = "handed_over"
        return {"status": "handed_over", "record": asdict(rec)}

    @app.get("/api/metrics")
    async def get_metrics():
        res_path = _REPO_ROOT / "results.json"
        eval_results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else None
        records = pipeline.list_records()
        return {
            "eval": eval_results,
            "live": {
                "processed": len(records),
                "escalations": sum(1 for r in records if r.ticket["escalation"]["escalate"]),
                "leads": sum(1 for r in records if r.ticket["sales_lead"]["is_lead"]),
                "injections": sum(1 for r in records if r.ticket["injection_detected"]),
                "needs_human": sum(1 for r in records if r.ticket["needs_human"]),
            },
        }

    @app.post("/api/demo/replay")
    async def demo_replay(count: int = 5):
        threads_dir = _REPO_ROOT / "dev" / "labelled" / "threads"
        if not threads_dir.exists():
            return {"replayed": 0, "tickets": []}
        sample_ids = ["D001", "D014", "D028", "D040", "D046", "D053"][: max(1, min(count, 10))]
        replayed = []
        for tid in sample_ids:
            p = threads_dir / f"{tid}.json"
            if not p.exists():
                continue
            thread = ThreadInput.model_validate(json.loads(p.read_text(encoding="utf-8")))
            await pipeline.process_thread(thread)
            replayed.append(tid)
        return {"replayed": len(replayed), "thread_ids": replayed}

    @app.get("/app", response_class=HTMLResponse)
    async def cockpit_page():
        p = _STATIC_DIR / "cockpit.html"
        if not p.exists():
            return HTMLResponse("<h1>Sentinel Cockpit</h1><p>UI building...</p>")
        return HTMLResponse(p.read_text(encoding="utf-8"))

    @app.get("/", response_class=HTMLResponse)
    async def landing_page():
        p = _STATIC_DIR / "index.html"
        if not p.exists():
            return HTMLResponse("<h1>Sentinel</h1><p>Landing page building...</p>")
        return HTMLResponse(p.read_text(encoding="utf-8"))

    return app


app = create_app()
