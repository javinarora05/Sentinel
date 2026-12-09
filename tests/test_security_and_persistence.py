"""Security, CSRF, trusted-proxy IP resolution, SQLite persistence, and isolation tests."""
from __future__ import annotations

import ipaddress
import json
import threading
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from agent.main import _parse_trusted_networks, create_app, resolve_client_ip
from agent.models import (
    BookingOut,
    EscalationOut,
    SalesLeadOut,
    TicketOut,
    UsageOut,
    VehicleOut,
)
from agent.storage import CockpitStorage


def _sample_thread(tid: str = "T_SEC_1", text: str = "Book service tomorrow morning"):
    return {
        "thread_id": tid,
        "dealership": "Sharma Motors",
        "now": "2027-01-13T10:00:00+05:30",
        "messages": [
            {
                "id": "m1",
                "channel": "whatsapp",
                "sender": "customer",
                "phone": "+919800000111",
                "ts": "2027-01-13T10:00:00+05:30",
                "type": "text",
                "text": text,
            }
        ],
    }


def _fake_ticket_out(tid: str) -> TicketOut:
    return TicketOut(
        thread_id=tid,
        customer_id="C_TEST_01",
        intent="service_booking",
        vehicle=VehicleOut(model="Kia Seltos", reg_number="KA00TEST01"),
        issue_category="periodic_service",
        urgency="medium",
        mood="neutral",
        requested_slot=None,
        booking=BookingOut(status="awaiting_customer", slot_id=None, ticket_id="T00100"),
        escalation=EscalationOut(escalate=False, reason="none"),
        sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
        injection_detected=False,
        needs_human=False,
        usage=UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0),
    )


def _mock_request(client_host: str, xff: str = ""):
    headers = {"x-forwarded-for": xff} if xff else {}
    return SimpleNamespace(client=SimpleNamespace(host=client_host), headers=headers)


# --- 1. Trusted Proxy IP Resolution ---

def test_trusted_proxy_ip_resolution_cases():
    nets = _parse_trusted_networks("10.0.0.0/8, 127.0.0.1/32")

    # Direct local request when client is not a configured proxy -> ignore XFF
    direct_req = _mock_request("198.51.100.7", xff="1.2.3.4")
    assert resolve_client_ip(direct_req, nets) == "198.51.100.7"

    # Empty trusted proxies -> always ignore XFF even from 127.0.0.1
    assert resolve_client_ip(_mock_request("127.0.0.1", xff="203.0.113.9"), []) == "127.0.0.1"

    # Request through configured trusted proxy -> resolves real client IP
    proxied_req = _mock_request("10.1.2.3", xff="203.0.113.5")
    assert resolve_client_ip(proxied_req, nets) == "203.0.113.5"

    # Spoofed leftmost XFF + real client + trusted internal proxy chain (right-to-left)
    spoof_req = _mock_request("10.1.2.3", xff="1.2.3.4, 203.0.113.9, 10.9.8.7")
    assert resolve_client_ip(spoof_req, nets) == "203.0.113.9"

    # Missing or malformed XFF headers
    assert resolve_client_ip(_mock_request("10.1.2.3", xff=""), nets) == "10.1.2.3"
    malformed_req = _mock_request("10.1.2.3", xff="not-an-ip, 10.0.0.9")
    assert resolve_client_ip(malformed_req, nets) == "10.0.0.9"
    malformed_tail = _mock_request("10.1.2.3", xff="203.0.113.5, garbage")
    assert resolve_client_ip(malformed_tail, nets) == "10.1.2.3"


# --- 2. Authentication, Cookie Sessions, CSRF & Brute-Force Rate Limit ---

def test_advisor_auth_fail_closed_and_unauthenticated_rejections(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("SENTINEL_ADVISOR_TOKEN", "")
    app = create_app()
    client = TestClient(app)

    # Fail closed (503) when advisor auth is not configured
    assert client.get("/api/tickets?scope=live").status_code == 503
    assert client.post("/api/tickets/T1/approve").status_code == 503
    assert client.post("/api/advisor/login", json={"token": "anything"}).status_code == 503


def test_cookie_session_csrf_origin_logout_and_bruteforce(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("SENTINEL_ADVISOR_TOKEN", "super-secret-advisor-pw")
    monkeypatch.setenv("SENTINEL_SESSION_SECRET", "session-hmac-key-for-tests-123456")
    monkeypatch.setenv("LOGIN_RPM", "3")
    monkeypatch.setenv("ADVISOR_COOKIE_SECURE", "1")
    app = create_app()

    async def fake_create_ticket(**kwargs):
        return "T00777", None, "open"

    monkeypatch.setattr(app.state.pipeline.tools, "create_ticket", fake_create_ticket)
    client = TestClient(app, base_url="https://testserver")

    # Seed one live ticket
    assert client.post("/process", json=_sample_thread("T_AUTH_1")).status_code == 200

    # Unauthenticated live scope & mutations rejected (401)
    assert client.get("/api/tickets?scope=live").status_code == 401
    assert client.post("/api/tickets/T_AUTH_1/approve").status_code == 401
    assert client.post("/api/tickets/T_AUTH_1/handover").status_code == 401
    assert client.post("/api/tickets/T_AUTH_1/undo").status_code == 401

    # Public demo scope does NOT leak live customer ticket T_AUTH_1
    demo_body = client.get("/api/tickets").json()
    assert demo_body["scope"] == "demo"
    assert all(r["ticket"]["thread_id"] != "T_AUTH_1" for r in demo_body["tickets"])

    # Wrong token rejected; valid login sets HttpOnly, SameSite=Lax, Secure cookie & CSRF token
    assert client.post("/api/advisor/login", json={"token": "wrong"}).status_code == 401
    r_login = client.post("/api/advisor/login", json={"token": "super-secret-advisor-pw"})
    assert r_login.status_code == 200
    login_data = r_login.json()
    assert login_data["authenticated"] is True
    assert "super-secret-advisor-pw" not in r_login.text
    csrf_tok = login_data["csrf_token"]
    set_cookie = r_login.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "secure" in set_cookie

    # Cookie-authenticated state change WITHOUT CSRF -> 403
    assert client.post("/api/tickets/T_AUTH_1/approve").status_code == 403
    # Cookie-authenticated state change with wrong Origin -> 403
    assert client.post(
        "/api/tickets/T_AUTH_1/approve",
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://evil.example"},
    ).status_code == 403

    # Cookie-authenticated state change WITH valid CSRF + Origin -> 200, plus handover + undo
    assert client.post(
        "/api/tickets/T_AUTH_1/approve",
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://testserver"},
    ).status_code == 200
    assert client.post(
        "/api/tickets/T_AUTH_1/handover",
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://testserver"},
    ).status_code == 200
    r_undo = client.post(
        "/api/tickets/T_AUTH_1/undo",
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://testserver"},
    )
    assert r_undo.status_code == 200
    assert r_undo.json()["status"] == "approved"

    # Logout clears cookie; subsequent live request fails (401)
    assert client.post(
        "/api/advisor/logout",
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://testserver"},
    ).status_code == 200
    assert client.get("/api/tickets?scope=live").status_code == 401

    # Brute-force login rate limit triggers 429 after LOGIN_RPM=3
    statuses = [client.post("/api/advisor/login", json={"token": "bad"}).status_code for _ in range(4)]
    assert 429 in statuses


# --- 3. Payload Validation, /process Burst & Zero Secret Exposure ---

def test_payload_limits_and_secret_non_exposure(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("LLM_API_KEY", "gsk_supersecret_key_1234567890")
    monkeypatch.setenv("SENTINEL_ADVISOR_TOKEN", "adv-secret-xyz")
    monkeypatch.setenv("PROCESS_BURST", "205")
    app = create_app()
    client = TestClient(app)

    # Oversized messages list (> 50) -> 422
    too_many = _sample_thread("T_BIG_1")
    too_many["messages"] = [too_many["messages"][0]] * 51
    assert client.post("/process", json=too_many).status_code == 422

    # Oversized Content-Length -> 413
    r_big = client.post(
        "/process",
        content=b"{" + b"a" * 140000 + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert r_big.status_code == 413

    # Disabled ALLOW_LIVE_DEMO blocks /api/demo/run-live (403)
    assert client.post(
        "/api/demo/run-live",
        headers={"X-Advisor-Token": "adv-secret-xyz"},
    ).status_code == 403

    # Secrets must NEVER appear in API responses or HTML assets
    for path in ("/health", "/api/metrics", "/api/tickets", "/", "/app"):
        resp = client.get(path)
        assert "gsk_supersecret_key_1234567890" not in resp.text
        assert "adv-secret-xyz" not in resp.text


# --- 4. SQLite Persistence, Recovery & Concurrent Writes ---

def test_sqlite_persistence_restart_recovery_and_concurrency(tmp_path, monkeypatch):
    db_file = tmp_path / "cockpit.db"
    monkeypatch.setenv("SENTINEL_DB_PATH", str(db_file))
    monkeypatch.setenv("SENTINEL_ADVISOR_TOKEN", "adv-persist-secret")

    # Concurrent multi-threaded writes directly against CockpitStorage
    store = CockpitStorage(str(db_file))
    errors: list[Exception] = []

    def _worker(idx: int):
        try:
            store.upsert_record(
                f"CONC_{idx}",
                {
                    "thread": _sample_thread(f"CONC_{idx}"),
                    "ticket": _fake_ticket_out(f"CONC_{idx}").model_dump(),
                    "summary": "service",
                    "why_quotes": {},
                    "tool_calls": 1,
                    "tool_retries": 0,
                    "tool_errors": [],
                    "latency_ms": 10,
                    "model_used": "test",
                    "advisor_status": "pending",
                    "trace_id": "t",
                    "edited_fields": {},
                    "audit_trail": [],
                },
            )
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert store.integrity_ok() is True
    assert len(store.list_records()) == 25
    store.close()

    # Same-container process restart simulation: new app rehydrates persisted live records
    app2 = create_app()
    client2 = TestClient(app2)
    r_live = client2.get("/api/tickets?scope=live", headers={"X-Advisor-Token": "adv-persist-secret"})
    assert r_live.status_code == 200
    assert r_live.json()["summary"]["processed"] == 25

    # Read-only / unwritable DB path falls back cleanly to memory without crashing
    bad_path = str(db_file / "impossible_child" / "db.sqlite")
    fallback_store = CockpitStorage(bad_path)
    assert fallback_store.persistent_mode == "memory_fallback"
    assert fallback_store.integrity_ok() is True
    fallback_store.close()
