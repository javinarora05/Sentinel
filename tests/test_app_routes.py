"""Integration tests for FastAPI routes (/, /app, /health, /api/metrics, /api/demo/replay)."""
from fastapi.testclient import TestClient

from agent.main import create_app
from agent.models import (
    BookingOut,
    EscalationOut,
    SalesLeadOut,
    TicketOut,
    UsageOut,
    VehicleOut,
)


def test_ui_and_health_routes():
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["product"] == "Sentinel"

    r_land = client.get("/")
    assert r_land.status_code == 200
    assert "SENTINEL" in r_land.text

    r_app = client.get("/app")
    assert r_app.status_code == 200
    assert "ADVISOR COCKPIT" in r_app.text

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert "live" in r_metrics.json()


def test_demo_replay_reads_bundled_demo_threads(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy-key")
    app = create_app()

    async def fake_process(thread):
        return TicketOut(
            thread_id=thread.thread_id,
            customer_id=None,
            intent="other",
            vehicle=VehicleOut(model=None, reg_number=None),
            issue_category="none",
            urgency="low",
            mood="neutral",
            requested_slot=None,
            booking=BookingOut(status="not_needed", slot_id=None, ticket_id="T00001"),
            escalation=EscalationOut(escalate=False, reason="none"),
            sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
            injection_detected=False,
            needs_human=False,
            usage=UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0),
        )

    monkeypatch.setattr(app.state.pipeline, "process_thread", fake_process)
    client = TestClient(app)
    resp = client.post("/api/demo/replay?count=3")
    assert resp.status_code == 200
    data = resp.json()
    assert data["replayed"] == 3
    assert len(data["thread_ids"]) == 3


def test_tickets_summary_and_advisor_edit_diff(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    app = create_app()

    async def fake_create_ticket(**kwargs):
        return "T00099", None, "open"

    monkeypatch.setattr(app.state.pipeline.tools, "create_ticket", fake_create_ticket)
    client = TestClient(app)

    # Replay without LLM key -> precomputed_demo_cache (or deterministic_no_key)
    r_rep = client.post("/api/demo/replay?count=2")
    assert r_rep.status_code == 200
    rep_data = r_rep.json()
    assert rep_data["replayed"] == 2
    assert rep_data["mode"] in ("precomputed_demo_cache", "deterministic_no_key")

    r_list = client.get("/api/tickets")
    assert r_list.status_code == 200
    body = r_list.json()
    assert body["summary"]["processed"] == 2
    tid = body["tickets"][0]["ticket"]["thread_id"]

    r_app = client.post(f"/api/tickets/{tid}/approve", json={"intent": "complaint", "urgency": "high"})
    assert r_app.status_code == 200
    rec = r_app.json()["record"]
    assert rec["advisor_status"] == "approved"
    assert rec["ticket"]["intent"] == "complaint"


def test_process_no_429_under_200_burst_while_demo_is_rate_limited(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")
    app = create_app()

    async def fake_process(thread):
        return TicketOut(
            thread_id=thread.thread_id,
            customer_id=None,
            intent="other",
            vehicle=VehicleOut(model=None, reg_number=None),
            issue_category="none",
            urgency="low",
            mood="neutral",
            requested_slot=None,
            booking=BookingOut(status="not_needed", slot_id=None, ticket_id="T00001"),
            escalation=EscalationOut(escalate=False, reason="none"),
            sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
            injection_detected=False,
            needs_human=False,
            usage=UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0),
        )

    monkeypatch.setattr(app.state.pipeline, "process_thread", fake_process)
    client = TestClient(app)
    base_thread = {
        "thread_id": "BURST_0",
        "dealership": "Sharma Motors",
        "now": "2027-01-13T10:00:00+05:30",
        "messages": [
            {
                "id": "m1",
                "channel": "whatsapp",
                "sender": "customer",
                "phone": "+919999999999",
                "ts": "2027-01-13T10:00:00+05:30",
                "type": "text",
                "text": "Hi",
            }
        ],
    }
    for i in range(200):
        payload = {**base_thread, "thread_id": f"BURST_{i}"}
        r = client.post("/process", json=payload)
        assert r.status_code == 200, f"Unexpected status {r.status_code} at i={i}"

    # Demo endpoint still enforces rate limit after demo_rpm
    statuses = [client.post("/api/demo/process", json=base_thread).status_code for _ in range(20)]
    assert 429 in statuses
