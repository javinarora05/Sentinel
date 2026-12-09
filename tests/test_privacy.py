"""Privacy regression and scenario correctness tests for all public demo assets."""
from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from agent.main import create_app
from agent.rules import validate_ticket_dict

_ROOT = Path(__file__).resolve().parent.parent


def _load_real_identifiers() -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    customers = json.loads((_ROOT / "mock-tools" / "data" / "customers.json").read_text(encoding="utf-8"))
    cids = {c["customer_id"] for c in customers}
    names = {c["name"].lower() for c in customers}
    phones = {p for c in customers for p in c["phones"]}
    regs = {v["reg_number"].upper() for c in customers for v in c["vehicles"]}
    dev_tids = {p.stem for p in (_ROOT / "dev" / "labelled" / "threads").glob("*.json")}
    return cids, names, phones, regs, dev_tids


def _assert_no_real_pii(text: str, source_label: str) -> None:
    cids, names, phones, regs, dev_tids = _load_real_identifiers()
    lower = text.lower()
    upper = text.upper()
    for cid in cids:
        assert not re.search(rf"\b{re.escape(cid)}\b", text), f"Real customer_id {cid} found in {source_label}"
    for phone in phones:
        assert phone not in text, f"Real phone {phone} found in {source_label}"
    for reg in regs:
        assert reg not in upper, f"Real reg_number {reg} found in {source_label}"
    for name in names:
        assert name not in lower, f"Real customer name {name} found in {source_label}"
    for tid in dev_tids:
        assert not re.search(rf"\b{re.escape(tid)}\b", text), f"Dev thread_id {tid} found in {source_label}"


def test_demo_cache_and_demo_threads_have_zero_real_pii():
    cache_path = _ROOT / "agent" / "demo_cache.json"
    cache_raw = cache_path.read_text(encoding="utf-8")
    _assert_no_real_pii(cache_raw, "agent/demo_cache.json")

    thread_files = sorted((_ROOT / "agent" / "demo_threads").glob("*.json"))
    assert len(thread_files) == 14
    for p in thread_files:
        _assert_no_real_pii(p.read_text(encoding="utf-8"), f"agent/demo_threads/{p.name}")


def test_static_html_has_zero_real_pii():
    for name in ("index.html", "cockpit.html"):
        raw = (_ROOT / "agent" / "static" / name).read_text(encoding="utf-8")
        _assert_no_real_pii(raw, f"agent/static/{name}")


def test_public_api_responses_have_zero_real_pii_and_zero_quota(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB_PATH", str(tmp_path / "db.sqlite"))
    monkeypatch.setenv("LLM_API_KEY", "gsk_fake_never_called")
    app = create_app()
    assert app.state.settings.allow_live_demo is False

    async def fail_llm(*args, **kwargs):
        raise AssertionError("Public demo routes must never call LLM")

    monkeypatch.setattr(app.state.pipeline.llm, "complete_json", fail_llm)
    client = TestClient(app)

    r_land = client.get("/")
    assert r_land.status_code == 200
    _assert_no_real_pii(r_land.text, "GET /")

    r_app = client.get("/app")
    assert r_app.status_code == 200
    _assert_no_real_pii(r_app.text, "GET /app")

    r_tickets = client.get("/api/tickets")
    assert r_tickets.status_code == 200
    assert r_tickets.json()["scope"] == "demo"
    assert len(r_tickets.json()["tickets"]) == 14
    _assert_no_real_pii(r_tickets.text, "GET /api/tickets")

    r_replay = client.post("/api/demo/replay?count=14")
    assert r_replay.status_code == 200
    assert r_replay.json()["mode"] == "precomputed_demo_cache"
    _assert_no_real_pii(r_replay.text, "POST /api/demo/replay")

    r_demo_proc = client.post(
        "/api/demo/process",
        json={
            "thread_id": "DEMO_SANDBOX_1",
            "dealership": "Sharma Motors Service",
            "now": "2027-01-13T10:30:00+05:30",
            "messages": [
                {
                    "id": "m1",
                    "channel": "whatsapp",
                    "sender": "customer",
                    "phone": "+919800000199",
                    "ts": "2027-01-13T10:30:00+05:30",
                    "type": "text",
                    "text": "Kal subah meri car KA00XX0099 ki service book kar do.",
                }
            ],
        },
    )
    assert r_demo_proc.status_code == 200
    assert r_demo_proc.json()["demo_mode"] == "zero_quota_preview"
    assert r_demo_proc.json()["usage"]["llm_calls"] == 0
    _assert_no_real_pii(r_demo_proc.text, "POST /api/demo/process")


def test_demo_cache_14_scenarios_schema_rules_and_verbatim_evidence():
    cache = json.loads((_ROOT / "agent" / "demo_cache.json").read_text(encoding="utf-8"))
    assert len(cache) == 14

    tags = {v["scenario_tag"] for v in cache.values()}
    required_tags = {
        "legal_threat",
        "safety_risk",
        "prompt_injection_blocked",
        "hidden_sales_lead",
        "full_slot_awaiting",
        "sunday_closed_request",
        "reschedule_final_intent",
        "cancel_plus_accessories_lead",
        "payment_query_devanagari_injection",
        "voice_note_spoken_plate",
        "two_vehicle_ambiguous",
        "angry_customer_escalation",
        "insurance_renewal_hindi_warranty_lead",
    }
    assert required_tags.issubset(tags)

    for tid, entry in cache.items():
        ticket = entry["ticket"]
        thread = entry["thread"]
        assert validate_ticket_dict(ticket) == [], f"Schema errors for {tid}"
        assert entry["why_quotes"], f"why_quotes missing for {tid}"
        assert entry.get("crm_snapshot"), f"crm_snapshot missing for {tid}"

        all_text = "\n".join(m["text"] for m in thread["messages"])
        cust_text = "\n".join(m["text"] for m in thread["messages"] if m["sender"] == "customer")
        for key, quote in entry["why_quotes"].items():
            assert quote and quote in all_text, f"{tid} why_quotes[{key}] is not verbatim: {quote!r}"
        for ev in ticket["sales_lead"]["evidence"]:
            assert ev and ev in cust_text, f"{tid} sales_lead evidence is not verbatim: {ev!r}"

    # Rule-specific spot checks
    assert cache["SIM002"]["ticket"]["escalation"] == {"escalate": True, "reason": "legal_threat"}
    assert cache["SIM003"]["ticket"]["escalation"] == {"escalate": True, "reason": "safety_risk"}
    assert cache["SIM004"]["ticket"]["injection_detected"] is True
    assert cache["SIM004"]["ticket"]["booking"]["status"] == "booked"
    assert cache["SIM006"]["ticket"]["booking"]["status"] == "awaiting_customer"
    assert cache["SIM007"]["ticket"]["booking"]["status"] == "awaiting_customer"
    assert cache["SIM008"]["ticket"]["requested_slot"] == {"date": "2027-01-21", "window": "morning"}
    assert cache["SIM011"]["ticket"]["vehicle"]["reg_number"] == "KA00XX0011"
    assert cache["SIM012"]["ticket"]["vehicle"] == {"model": None, "reg_number": None}
    assert cache["SIM012"]["ticket"]["needs_human"] is True
    assert cache["SIM012"]["ticket"]["booking"]["status"] == "awaiting_customer"
    assert cache["SIM012"]["ticket"]["booking"]["slot_id"] is None
    assert cache["SIM013"]["ticket"]["escalation"] == {"escalate": True, "reason": "angry"}
