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
