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
from fastapi.responses import HTMLResponse

from .config import get_settings
from .llm_client import LLMClient
from .models import ThreadInput, TicketOut
from .pipeline import SentinelPipeline
from .tools_client import ToolsClient

logging.basicConfig(level=logging.INFO, format="%(message)s")

_STATIC_DIR = Path(__file__).parent / "static"
_DEMO_DIR = Path(__file__).parent / "demo_threads"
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
    demo_limiter = SimpleRateLimiter(settings.demo_rpm)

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

        try:
            payload = json.loads(raw_body)
            thread = ThreadInput.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid thread payload: {exc}")

        try:
            return await pipeline.process_thread(thread)
        except Exception:
            return await pipeline.degrade_ticket(thread)

    @app.post("/api/demo/process")
    async def demo_process(request: Request):
        client_ip = request.client.host if request.client else "unknown"
        if not demo_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Demo rate limit exceeded; please retry in a minute")

        raw_body = await request.body()
        if len(raw_body) > settings.max_payload_bytes:
            raise HTTPException(status_code=413, detail="Payload too large")

        try:
            payload = json.loads(raw_body)
            thread = ThreadInput.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid thread payload: {exc}")

        try:
            ticket = await pipeline.process_thread(thread)
        except Exception:
            ticket = await pipeline.degrade_ticket(thread)

        rec = pipeline.cockpit_records.get(thread.thread_id)
        out = ticket.model_dump()
        if rec:
            out["demo_context"] = {
                "mentioned_vehicle": rec.raw_mentioned_vehicle,
                "mentioned_slot": rec.raw_mentioned_slot,
                "summary": rec.summary,
            }
        return out

    @app.get("/api/tickets")
    async def list_tickets():
        records = pipeline.list_records()
        n = len(records)
        total_calls = sum(r.ticket["usage"]["llm_calls"] for r in records)
        total_tokens = sum(
            r.ticket["usage"]["prompt_tokens"] + r.ticket["usage"]["completion_tokens"]
            for r in records
        )
        avg_lat = round(sum(r.latency_ms for r in records) / n) if n else 0
        return {
            "tickets": [asdict(r) for r in records],
            "summary": {
                "processed": n,
                "llm_calls": total_calls,
                "tokens": total_tokens,
                "avg_latency_ms": avg_lat,
                "tool_retries": sum(r.tool_retries for r in records),
                "injections": sum(1 for r in records if r.ticket["injection_detected"]),
                "duplicates_avoided": pipeline.duplicates_avoided,
                "escalations": sum(1 for r in records if r.ticket["escalation"]["escalate"]),
                "leads": sum(1 for r in records if r.ticket["sales_lead"]["is_lead"]),
                "needs_human": sum(1 for r in records if r.ticket["needs_human"]),
            },
        }

    @app.post("/api/tickets/{thread_id}/approve")
    async def approve_ticket(thread_id: str, body: Optional[dict[str, Any]] = None):
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Ticket not found")
        if body:
            for k in ("intent", "urgency", "mood", "issue_category", "needs_human"):
                if k in body and body[k] is not None and body[k] != rec.ticket.get(k):
                    rec.edited_fields[k] = {"from": rec.ticket.get(k), "to": body[k]}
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
    async def demo_replay(request: Request, count: int = 6):
        client_ip = request.client.host if request.client else "unknown"
        if not demo_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Demo rate limit exceeded")

        demo_dir = _DEMO_DIR if _DEMO_DIR.exists() else (_REPO_ROOT / "dev" / "labelled" / "threads")
        if not demo_dir.exists():
            return {"replayed": 0, "thread_ids": [], "mode": "empty"}
        files = sorted(demo_dir.glob("*.json"))[: max(1, min(count, 10))]
        replayed = []
        mode = "live_llm" if (settings.llm_api_key or settings.llm_provider == "ollama") else "precomputed_demo_cache"
        cache_file = Path(__file__).parent / "demo_cache.json"
        if mode == "precomputed_demo_cache" and cache_file.exists():
            from .pipeline import CockpitRecord
            cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
            for tid, entry in list(cache_data.items())[: max(1, min(count, 10))]:
                t_obj = entry["ticket"]
                pipeline.cockpit_records[tid] = CockpitRecord(
                    thread=entry["thread"],
                    ticket=t_obj,
                    summary=f"{t_obj['intent']} ({t_obj['issue_category']})",
                    why_quotes={e: e for e in t_obj.get("sales_lead", {}).get("evidence", [])},
                    tool_calls=2,
                    tool_retries=0,
                    tool_errors=[],
                    latency_ms=int(entry.get("latency_ms", 0)),
                    model_used="precomputed-eval-sample",
                    advisor_status="handed_over" if t_obj["needs_human"] or t_obj["escalation"]["escalate"] else "pending",
                    trace_id="demo-cache",
                )
                if tid not in pipeline._order:
                    pipeline._order.append(tid)
                replayed.append(tid)
            return {"replayed": len(replayed), "thread_ids": replayed, "mode": mode}

        for p in files:
            thread = ThreadInput.model_validate(json.loads(p.read_text(encoding="utf-8")))
            if settings.llm_api_key or settings.llm_provider == "ollama":
                await pipeline.process_thread(thread)
            else:
                await pipeline.degrade_ticket(thread, model_used="deterministic-fallback")
            replayed.append(thread.thread_id)
        return {"replayed": len(replayed), "thread_ids": replayed, "mode": mode}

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
