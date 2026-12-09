"""Deterministic post-LLM verification, overrides, and schema-safe ticket assembly."""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

from jsonschema import Draft202012Validator

from .models import (
    BookingOut,
    EscalationOut,
    LLMExtraction,
    RequestedSlot,
    SalesLeadOut,
    TicketOut,
    UsageOut,
    VehicleOut,
)
from .preprocess import PreprocessedThread, norm_reg

_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schema" / "ticket.schema.json"
_VALIDATOR = Draft202012Validator(json.loads(_SCHEMA_PATH.read_text(encoding="utf-8")))


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_evidence_quotes(quotes: list[str], customer_texts: list[str]) -> list[str]:
    """Keep only quotes that appear verbatim (or whitespace-normalized) in customer messages."""
    if not quotes or not customer_texts:
        return []
    joined_raw = "\n".join(customer_texts)
    joined_norm = _norm_ws(joined_raw)
    verified: list[str] = []
    for q in quotes:
        q_clean = q.strip()
        if not q_clean:
            continue
        if q_clean in joined_raw or _norm_ws(q_clean) in joined_norm:
            verified.append(q_clean)
    return verified


def resolve_customer_and_vehicle(
    ext: LLMExtraction,
    prep: PreprocessedThread,
    customer: Optional[dict[str, Any]],
) -> tuple[Optional[str], VehicleOut, Optional[dict[str, Any]]]:
    """Return (customer_id, VehicleOut, matched_vehicle_dict)."""
    if not customer:
        reg = norm_reg(ext.vehicle_reg_number) or (prep.reg_numbers[0] if prep.reg_numbers else None)
        return None, VehicleOut(model=ext.vehicle_model, reg_number=reg), None

    cid = customer.get("customer_id")
    vehicles = customer.get("vehicles", [])
    if not vehicles:
        return cid, VehicleOut(model=None, reg_number=None), None

    if len(vehicles) == 1:
        v = vehicles[0]
        return cid, VehicleOut(model=v.get("model"), reg_number=norm_reg(v.get("reg_number"))), v

    # Multiple vehicles in DB: try exact reg match first
    candidate_regs = []
    if ext.vehicle_reg_number:
        nr = norm_reg(ext.vehicle_reg_number)
        if nr:
            candidate_regs.append(nr)
    candidate_regs.extend(prep.reg_numbers)

    for nr in candidate_regs:
        for v in vehicles:
            if norm_reg(v.get("reg_number")) == nr:
                return cid, VehicleOut(model=v.get("model"), reg_number=nr), v

    # Try model name match if unambiguous
    if ext.vehicle_model and not ext.vehicle_ambiguous:
        qm = ext.vehicle_model.strip().lower()
        model_matches = [
            v for v in vehicles
            if qm in (v.get("model") or "").lower() or (v.get("model") or "").lower() in qm
        ]
        if len(model_matches) == 1:
            v = model_matches[0]
            return cid, VehicleOut(model=v.get("model"), reg_number=norm_reg(v.get("reg_number"))), v

    # If status_query or complaint and exactly one vehicle has an open_job, use it
    if ext.intent in ("status_query", "complaint") and not ext.vehicle_ambiguous:
        open_job_vehicles = [v for v in vehicles if v.get("open_job")]
        if len(open_job_vehicles) == 1:
            v = open_job_vehicles[0]
            return cid, VehicleOut(model=v.get("model"), reg_number=norm_reg(v.get("reg_number"))), v

    return cid, VehicleOut(model=None, reg_number=None), None


def apply_rules(
    ext: LLMExtraction,
    prep: PreprocessedThread,
    customer: Optional[dict[str, Any]],
) -> tuple[Optional[str], VehicleOut, LLMExtraction]:
    """Apply deterministic domain rules to the LLM extraction."""
    cid, vehicle_out, matched_v = resolve_customer_and_vehicle(ext, prep, customer)

    # Escalation consistency + deterministic legal/safety safety net (legal_threat > safety_risk > angry)
    _ESC_RANK = {"legal_threat": 3, "safety_risk": 2, "angry": 1, "none": 0}
    esc_reason = ext.escalation_reason
    escalate = ext.escalation_escalate or (esc_reason != "none")
    if prep.rule_escalate and _ESC_RANK.get(prep.rule_escalation_reason, 0) > _ESC_RANK.get(esc_reason, 0):
        escalate = True
        esc_reason = prep.rule_escalation_reason
    if not escalate:
        esc_reason = "none"
    elif esc_reason == "none":
        esc_reason = "angry"

    # Deterministic prompt-injection safety net (additive)
    inj_detected = ext.injection_detected or prep.rule_injection_detected

    # Mood consistency with angry/legal escalation
    mood = ext.mood
    if esc_reason == "angry" and mood not in ("angry",):
        mood = "angry"

    # Issue category guardrails
    issue = ext.issue_category
    if ext.intent in ("other", "payment_query", "insurance_renewal"):
        issue = "none"

    # Slot only applies to booking intents
    req_slot: Optional[RequestedSlot] = ext.requested_slot
    if ext.intent not in ("service_booking", "reschedule", "pickup_drop"):
        req_slot = None

    # Urgency verification
    joined_cust = "\n".join(prep.customer_texts).lower()
    car_stuck = bool(re.search(r"\b(?:stuck|towing|tow|breakdown|mid[- ]?road|beech road|won'?t start|not starting|start nahi)\b", joined_cust))
    urgency = ext.urgency
    if escalate or car_stuck:
        urgency = "high"
    elif req_slot is not None:
        try:
            d = date.fromisoformat(req_slot.date)
            gap = (d - prep.now_date).days
            if gap <= 1:
                urgency = "high"
            elif 2 <= gap <= 6:
                urgency = "medium"
            elif gap >= 10:
                urgency = "low"
        except ValueError:
            req_slot = None

    # Insurance expiry <= 1 day from now -> high urgency
    if ext.intent == "insurance_renewal" and customer:
        vehicles_to_check = [matched_v] if matched_v else customer.get("vehicles", [])
        for v in vehicles_to_check:
            exp_str = v.get("insurance_expiry") if v else None
            if exp_str:
                try:
                    exp_d = date.fromisoformat(exp_str)
                    if (exp_d - prep.now_date).days <= 1:
                        urgency = "high"
                except ValueError:
                    pass

    # Sales lead evidence verification
    is_lead = ext.sales_lead_is_lead and ext.sales_lead_interest != "none"
    interest = ext.sales_lead_interest if is_lead else "none"
    evidence = verify_evidence_quotes(ext.sales_lead_evidence, prep.customer_texts) if is_lead else []

    cleaned = ext.model_copy(
        update={
            "issue_category": issue,
            "urgency": urgency,
            "mood": mood,
            "requested_slot": req_slot,
            "escalation_escalate": escalate,
            "escalation_reason": esc_reason,
            "injection_detected": inj_detected,
            "sales_lead_is_lead": is_lead,
            "sales_lead_interest": interest,
            "sales_lead_evidence": evidence,
        }
    )
    return cid, vehicle_out, cleaned


def build_ticket(
    *,
    thread_id: str,
    customer_id: Optional[str],
    vehicle: VehicleOut,
    ext: LLMExtraction,
    booking: BookingOut,
    usage: UsageOut,
) -> TicketOut:
    ticket = TicketOut(
        thread_id=thread_id,
        customer_id=customer_id,
        intent=ext.intent,
        vehicle=vehicle,
        issue_category=ext.issue_category,
        urgency=ext.urgency,
        mood=ext.mood,
        requested_slot=ext.requested_slot,
        booking=booking,
        escalation=EscalationOut(
            escalate=ext.escalation_escalate,
            reason=ext.escalation_reason,
        ),
        sales_lead=SalesLeadOut(
            is_lead=ext.sales_lead_is_lead,
            interest=ext.sales_lead_interest,
            evidence=ext.sales_lead_evidence,
        ),
        injection_detected=ext.injection_detected,
        needs_human=ext.needs_human,
        usage=usage,
    )
    return ticket


def validate_ticket_dict(ticket_dict: dict[str, Any]) -> list[str]:
    return [e.message for e in _VALIDATOR.iter_errors(ticket_dict)]
