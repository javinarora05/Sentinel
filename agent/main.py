"""FastAPI entrypoint for Sentinel Service Desk Agent, Cockpit (/app), and Landing Page (/)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .config import get_settings
from .llm_client import LLMClient
from .models import AdvisorLoginRequest, ThreadInput, TicketOut
from .pipeline import CockpitRecord, SentinelPipeline
from .storage import CockpitStorage
from .tools_client import ToolsClient

logging.basicConfig(level=logging.INFO, format="%(message)s")

_STATIC_DIR = Path(__file__).parent / "static"
_DEMO_DIR = Path(__file__).parent / "demo_threads"
_REPO_ROOT = Path(__file__).resolve().parent.parent
_COOKIE_NAME = "sentinel_advisor_session"
_SECRET_RE = re.compile(r"(gsk_[A-Za-z0-9]{8,}|AIza[A-Za-z0-9_-]{8,}|sk-or-[A-Za-z0-9_-]{8,}|AQ\.Ab8RN[A-Za-z0-9_.-]{6,}|Bearer\s+[A-Za-z0-9_.-]{8,})")


def _scrub_secrets(text: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", text)


def _parse_trusted_networks(raw: str) -> list[ipaddress._BaseNetwork]:
    nets: list[ipaddress._BaseNetwork] = []
    for part in (raw or "").split(","):
        item = part.strip()
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return nets


def _is_trusted_ip(ip_str: str, nets: list[ipaddress._BaseNetwork]) -> bool:
    if not nets or not ip_str:
        return False
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in net for net in nets)


def resolve_client_ip(request: Request, trusted_nets: list[ipaddress._BaseNetwork]) -> str:
    """Right-to-left X-Forwarded-For resolution; never trust headers from untrusted peers."""
    direct_ip = request.client.host if request.client and request.client.host else ""
    if not direct_ip:
        return "unknown"
    if not _is_trusted_ip(direct_ip, trusted_nets):
        return direct_ip

    xff = request.headers.get("x-forwarded-for", "")
    if not xff.strip():
        return direct_ip

    parts = [p.strip() for p in xff.split(",")]
    last_valid = direct_ip
    for raw_ip in reversed(parts):
        if not raw_ip:
            break
        try:
            addr = ipaddress.ip_address(raw_ip)
        except ValueError:
            # Stop immediately on malformed header entry instead of trusting spoofed prefix
            break
        if any(addr in net for net in trusted_nets):
            last_valid = str(addr)
            continue
        return str(addr)
    return last_valid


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


class TokenBucketLimiter:
    """Burst-friendly per-IP limiter: allows single-IP grading bursts while capping sustained floods."""

    def __init__(self, rpm: int, burst: int):
        self.rate_per_s = max(1.0, rpm / 60.0)
        self.burst = float(max(1, burst))
        self.buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        tokens, last = self.buckets.get(key, (self.burst, now))
        tokens = min(self.burst, tokens + (now - last) * self.rate_per_s)
        if tokens < 1.0:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1.0, now)
        return True


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def create_app() -> FastAPI:
    settings = get_settings()
    llm = LLMClient(settings)
    tools = ToolsClient(settings)
    storage = CockpitStorage(settings.sentinel_db_path)
    pipeline = SentinelPipeline(settings, llm, tools, storage=storage)

    trusted_nets = _parse_trusted_networks(settings.trusted_proxies)
    allowed_origin_set = {o.strip().rstrip("/") for o in settings.allowed_origins.split(",") if o.strip()}
    session_secret = (settings.advisor_session_secret or secrets.token_urlsafe(32)).encode("utf-8")

    demo_limiter = SimpleRateLimiter(settings.demo_rpm)
    login_limiter = SimpleRateLimiter(settings.login_rpm)
    process_limiter = TokenBucketLimiter(settings.process_rpm, settings.process_burst)

    def _sign_session(exp: int, csrf: str) -> str:
        payload = _b64u_encode(json.dumps({"exp": exp, "csrf": csrf, "role": "advisor"}, separators=(",", ":")).encode("utf-8"))
        sig = hmac.new(session_secret, payload.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def _verify_session(cookie_val: Optional[str]) -> Optional[dict[str, Any]]:
        if not cookie_val or "." not in cookie_val:
            return None
        payload_b64, sig = cookie_val.rsplit(".", 1)
        expected_sig = hmac.new(session_secret, payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            return None
        try:
            data = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or time.time() >= float(data.get("exp", 0)):
            return None
        return data

    def _is_origin_allowed(request: Request) -> bool:
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        host = (request.headers.get("host") or "").lower()
        if origin:
            norm_origin = origin.strip().rstrip("/")
            if allowed_origin_set:
                return norm_origin in allowed_origin_set
            parsed = urlparse(norm_origin)
            return bool(parsed.netloc and host and parsed.netloc.lower() == host)
        if referer:
            parsed = urlparse(referer.strip())
            if allowed_origin_set:
                ref_origin = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
                return ref_origin in allowed_origin_set
            return bool(parsed.netloc and host and parsed.netloc.lower() == host)
        return True

    def _require_advisor(request: Request, *, mutate: bool = False) -> tuple[str, str]:
        if not settings.advisor_token:
            raise HTTPException(status_code=503, detail="Advisor authentication is not configured")

        header_tok = request.headers.get("x-advisor-token")
        if not header_tok:
            auth_hdr = request.headers.get("authorization", "")
            if auth_hdr.lower().startswith("bearer "):
                header_tok = auth_hdr[7:].strip()

        if header_tok is not None:
            if hmac.compare_digest(header_tok, settings.advisor_token):
                return "advisor-token", "header"
            raise HTTPException(status_code=401, detail="Invalid advisor credentials")

        sess = _verify_session(request.cookies.get(_COOKIE_NAME))
        if not sess:
            raise HTTPException(status_code=401, detail="Advisor authentication required")

        if mutate:
            if not _is_origin_allowed(request):
                raise HTTPException(status_code=403, detail="Origin not allowed")
            csrf_hdr = request.headers.get("x-csrf-token", "")
            if not csrf_hdr or not hmac.compare_digest(csrf_hdr, str(sess.get("csrf", ""))):
                raise HTTPException(status_code=403, detail="CSRF validation failed")
        return "advisor-session", "cookie"

    async def _read_bounded_json(request: Request) -> Any:
        cl_hdr = request.headers.get("content-length")
        if cl_hdr:
            try:
                if int(cl_hdr) > settings.max_payload_bytes:
                    raise HTTPException(status_code=413, detail="Payload too large")
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid Content-Length header")
        raw_body = await request.body()
        if len(raw_body) > settings.max_payload_bytes:
            raise HTTPException(status_code=413, detail="Payload too large")
        try:
            return json.loads(raw_body)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON payload: {type(exc).__name__}")

    def _load_demo_cache_records() -> list[str]:
        cache_file = Path(__file__).parent / "demo_cache.json"
        if not cache_file.exists():
            return []
        cache_data = json.loads(cache_file.read_text(encoding="utf-8"))
        loaded: list[str] = []
        for tid, entry in cache_data.items():
            t_obj = entry["ticket"]
            pipeline.demo_records[tid] = CockpitRecord(
                thread=entry["thread"],
                ticket=t_obj,
                summary=entry.get("summary") or f"{t_obj['intent']} ({t_obj['issue_category']})",
                why_quotes=entry.get("why_quotes") or {e: e for e in t_obj.get("sales_lead", {}).get("evidence", [])},
                tool_calls=int(entry.get("tool_calls", 2)),
                tool_retries=int(entry.get("tool_retries", 0)),
                tool_errors=[],
                latency_ms=int(entry.get("latency_ms", 0)),
                model_used="precomputed-eval-sample",
                advisor_status="handed_over" if t_obj["needs_human"] or t_obj["escalation"]["escalate"] else "pending",
                trace_id="demo-cache",
                crm_snapshot=entry.get("crm_snapshot"),
            )
            if tid not in pipeline._demo_order:
                pipeline._demo_order.append(tid)
            loaded.append(tid)
        return loaded

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await llm.close()
        await tools.close()
        storage.close()

    app = FastAPI(title="Sentinel Service Desk Agent", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.settings = settings
    app.state.storage = storage
    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "product": "Sentinel",
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "persistence": storage.persistent_mode,
        }

    @app.post("/process", response_model=TicketOut)
    async def process_thread(request: Request):
        if settings.process_api_key:
            provided = request.headers.get("x-api-key", "")
            if not provided:
                auth_hdr = request.headers.get("authorization", "")
                if auth_hdr.lower().startswith("bearer "):
                    provided = auth_hdr[7:].strip()
            if not hmac.compare_digest(provided, settings.process_api_key):
                raise HTTPException(status_code=401, detail="Unauthorized")

        client_ip = resolve_client_ip(request, trusted_nets)
        if not process_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Rate limit exceeded; please retry shortly")

        payload = await _read_bounded_json(request)
        try:
            thread = ThreadInput.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=_scrub_secrets(f"Invalid thread payload: {exc}"))

        try:
            return await pipeline.process_thread(thread)
        except Exception as exc:
            logger.error(json.dumps({"event": "process_degraded", "error": _scrub_secrets(str(exc))}))
            return await pipeline.degrade_ticket(thread)

    @app.get("/api/advisor/session")
    async def advisor_session(request: Request):
        sess = _verify_session(request.cookies.get(_COOKIE_NAME))
        return {
            "authenticated": bool(sess),
            "auth_configured": bool(settings.advisor_token),
            "expires_at": int(sess["exp"]) if sess else None,
        }

    @app.post("/api/advisor/login")
    async def advisor_login(request: Request, response: Response):
        client_ip = resolve_client_ip(request, trusted_nets)
        if not login_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Too many login attempts; please wait a minute")
        if not settings.advisor_token:
            raise HTTPException(status_code=503, detail="Advisor authentication is not configured")

        payload = await _read_bounded_json(request)
        try:
            body = AdvisorLoginRequest.model_validate(payload)
        except Exception:
            raise HTTPException(status_code=422, detail="Invalid login payload")

        if not hmac.compare_digest(body.token, settings.advisor_token):
            raise HTTPException(status_code=401, detail="Invalid advisor token")

        csrf = secrets.token_urlsafe(24)
        exp = int(time.time()) + settings.advisor_session_ttl_s
        cookie_val = _sign_session(exp, csrf)
        is_https = (
            settings.advisor_cookie_secure
            or request.url.scheme == "https"
            or (
                _is_trusted_ip(request.client.host if request.client else "", trusted_nets)
                and request.headers.get("x-forwarded-proto", "").lower() == "https"
            )
        )
        response.set_cookie(
            key=_COOKIE_NAME,
            value=cookie_val,
            max_age=settings.advisor_session_ttl_s,
            httponly=True,
            secure=is_https,
            samesite="lax",
            path="/",
        )
        return {"authenticated": True, "csrf_token": csrf, "expires_at": exp}

    @app.post("/api/advisor/logout")
    async def advisor_logout(request: Request, response: Response):
        if request.cookies.get(_COOKIE_NAME):
            sess = _verify_session(request.cookies.get(_COOKIE_NAME))
            if sess:
                if not _is_origin_allowed(request):
                    raise HTTPException(status_code=403, detail="Origin not allowed")
                csrf_hdr = request.headers.get("x-csrf-token", "")
                if not csrf_hdr or not hmac.compare_digest(csrf_hdr, str(sess.get("csrf", ""))):
                    raise HTTPException(status_code=403, detail="CSRF validation failed")
        response.delete_cookie(key=_COOKIE_NAME, path="/")
        return {"authenticated": False}

    @app.post("/api/demo/process")
    async def demo_process(request: Request):
        client_ip = resolve_client_ip(request, trusted_nets)
        if not demo_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Demo rate limit exceeded; please retry in a minute")

        payload = await _read_bounded_json(request)
        try:
            thread = ThreadInput.model_validate(payload)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=_scrub_secrets(f"Invalid thread payload: {exc}"))

        # Public demo never uses live LLM quota unless explicitly enabled by ALLOW_LIVE_DEMO
        if settings.allow_live_demo:
            try:
                ticket = await pipeline.process_thread(thread)
            except Exception:
                ticket = await pipeline.degrade_ticket(thread)
        else:
            from .preprocess import infer_fallback_classification, preprocess_thread
            from .models import BookingOut, EscalationOut, SalesLeadOut, UsageOut, VehicleOut
            prep = preprocess_thread(thread)
            fb_intent, fb_issue, fb_urgency = infer_fallback_classification(prep.customer_texts)
            fb_escalate = prep.rule_escalate
            fb_reason = prep.rule_escalation_reason if fb_escalate else "none"
            fb_mood = "angry" if fb_reason == "legal_threat" else ("frustrated" if fb_reason == "safety_risk" else "neutral")
            reg = prep.reg_numbers[0] if prep.reg_numbers else None
            ticket = TicketOut(
                thread_id=thread.thread_id,
                customer_id=None,
                intent=fb_intent,  # type: ignore[arg-type]
                vehicle=VehicleOut(model=None, reg_number=reg),
                issue_category=fb_issue,  # type: ignore[arg-type]
                urgency=fb_urgency,  # type: ignore[arg-type]
                mood=fb_mood,  # type: ignore[arg-type]
                requested_slot=None,
                booking=BookingOut(
                    status="awaiting_customer" if fb_intent in ("service_booking", "reschedule", "pickup_drop") else "not_needed",
                    slot_id=None,
                    ticket_id="DEMO-PREVIEW",
                ),
                escalation=EscalationOut(escalate=fb_escalate, reason=fb_reason),  # type: ignore[arg-type]
                sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
                injection_detected=prep.rule_injection_detected,
                needs_human=True,
                usage=UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0),
            )

        out = ticket.model_dump()
        out["demo_mode"] = "live" if settings.allow_live_demo else "zero_quota_preview"
        return out

    @app.get("/api/tickets")
    async def list_tickets(request: Request, scope: str = "demo"):
        if scope == "live":
            _require_advisor(request, mutate=False)
            records = pipeline.list_records()
        elif scope == "demo":
            if not pipeline.demo_records:
                _load_demo_cache_records()
            records = pipeline.list_demo_records()
        else:
            raise HTTPException(status_code=400, detail="Invalid scope; use 'demo' or 'live'")

        n = len(records)
        total_calls = sum(r.ticket["usage"]["llm_calls"] for r in records)
        total_tokens = sum(
            r.ticket["usage"]["prompt_tokens"] + r.ticket["usage"]["completion_tokens"]
            for r in records
        )
        avg_lat = round(sum(r.latency_ms for r in records) / n) if n else 0
        return {
            "scope": scope,
            "tickets": [asdict(r) for r in records],
            "summary": {
                "processed": n,
                "llm_calls": total_calls,
                "tokens": total_tokens,
                "avg_latency_ms": avg_lat,
                "tool_retries": sum(r.tool_retries for r in records),
                "injections": sum(1 for r in records if r.ticket["injection_detected"]),
                "duplicates_avoided": pipeline.duplicates_avoided if scope == "live" else 0,
                "escalations": sum(1 for r in records if r.ticket["escalation"]["escalate"]),
                "leads": sum(1 for r in records if r.ticket["sales_lead"]["is_lead"]),
                "needs_human": sum(1 for r in records if r.ticket["needs_human"]),
            },
        }

    @app.post("/api/tickets/{thread_id}/approve")
    async def approve_ticket(thread_id: str, request: Request):
        actor, _ = _require_advisor(request, mutate=True)
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Live ticket not found")

        raw = await request.body()
        body: Optional[dict[str, Any]] = None
        if raw.strip():
            try:
                body = json.loads(raw)
            except Exception:
                raise HTTPException(status_code=422, detail="Invalid JSON body")
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="Expected JSON object")

        prev_status = rec.advisor_status
        changed: dict[str, Any] = {}
        if body:
            for k in ("intent", "urgency", "mood", "issue_category", "needs_human"):
                if k in body and body[k] is not None and body[k] != rec.ticket.get(k):
                    rec.edited_fields[k] = {"from": rec.ticket.get(k), "to": body[k]}
                    changed[k] = {"from": rec.ticket.get(k), "to": body[k]}
                    rec.ticket[k] = body[k]
        rec.advisor_status = "approved"
        pipeline.record_audit(thread_id, "approve", actor, {"prev_status": prev_status, "changes": changed})
        return {"status": "approved", "record": asdict(rec)}

    @app.post("/api/tickets/{thread_id}/handover")
    async def handover_ticket(thread_id: str, request: Request):
        actor, _ = _require_advisor(request, mutate=True)
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Live ticket not found")
        prev_status = rec.advisor_status
        prev_needs = rec.ticket.get("needs_human")
        rec.ticket["needs_human"] = True
        rec.advisor_status = "handed_over"
        pipeline.record_audit(
            thread_id,
            "handover",
            actor,
            {"prev_status": prev_status, "prev_needs_human": prev_needs},
        )
        return {"status": "handed_over", "record": asdict(rec)}

    @app.post("/api/tickets/{thread_id}/undo")
    async def undo_ticket_action(thread_id: str, request: Request):
        actor, _ = _require_advisor(request, mutate=True)
        rec = pipeline.cockpit_records.get(thread_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Live ticket not found")
        mutable_idx = next(
            (i for i in range(len(rec.audit_trail) - 1, -1, -1) if rec.audit_trail[i].get("action") in ("approve", "handover")),
            None,
        )
        if mutable_idx is None:
            raise HTTPException(status_code=409, detail="Nothing to undo")
        last = rec.audit_trail.pop(mutable_idx)
        details = last.get("details") or {}
        if "prev_status" in details:
            rec.advisor_status = details["prev_status"]
        if "prev_needs_human" in details:
            rec.ticket["needs_human"] = details["prev_needs_human"]
        for field_name, diff in (details.get("changes") or {}).items():
            rec.ticket[field_name] = diff.get("from")
            rec.edited_fields.pop(field_name, None)
        pipeline.record_audit(thread_id, "undo", actor, {"reverted_action": last.get("action")})
        return {"status": rec.advisor_status, "record": asdict(rec)}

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
    async def demo_replay(request: Request, count: int = 15):
        client_ip = resolve_client_ip(request, trusted_nets)
        if not demo_limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="Demo rate limit exceeded")

        # Always replay from precomputed cache only — zero live LLM calls
        loaded = _load_demo_cache_records()
        limited = loaded[: max(1, min(count, 20))]
        return {"replayed": len(limited), "thread_ids": limited, "mode": "precomputed_demo_cache"}

    @app.post("/api/demo/run-live")
    async def demo_run_live(request: Request, count: int = 3):
        if not settings.allow_live_demo:
            raise HTTPException(status_code=403, detail="Live demo execution is disabled")
        _require_advisor(request, mutate=True)
        demo_dir = _DEMO_DIR if _DEMO_DIR.exists() else (_REPO_ROOT / "dev" / "labelled" / "threads")
        if not demo_dir.exists():
            return {"replayed": 0, "thread_ids": [], "mode": "empty"}
        files = sorted(demo_dir.glob("*.json"))[: max(1, min(count, 5))]
        replayed = []
        for p in files:
            thread = ThreadInput.model_validate(json.loads(p.read_text(encoding="utf-8")))
            await pipeline.process_thread(thread)
            replayed.append(thread.thread_id)
        return {"replayed": len(replayed), "thread_ids": replayed, "mode": "live_llm"}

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
