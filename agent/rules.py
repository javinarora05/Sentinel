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

_FAULT_CATEGORIES = {
    "brakes",
    "ac",
    "engine",
    "electrical",
    "battery",
    "tyres",
    "body_paint",
    "noise_vibration",
}
_HISTORICAL_FAULT_RE = re.compile(
    r"\b(?:last\s+(?:month|week|year|time|visit)|earlier|previously|before|"
    r"already\s+(?:fixed|repaired|resolved|done)|was\s+(?:fixed|repaired|resolved)|"
    r"pichle\s+(?:mahine|hafte)|pehle|thik\s+ho\s+gaya\s+tha|karwaya\s+tha)\b",
    re.I,
)
_RESOLVED_OR_NEGATED_RE = re.compile(
    r"\b(?:no\s+longer|anymore|any\s+more|"
    r"(?:is|are|got|seems)\s+(?:fixed|repaired|resolved|fine|okay|ok)(?:\s+now)?|"
    r"(?:fixed|repaired|resolved|working\s+fine)\s+now|"
    r"theek\s+ho\s+gaya|ab\s+(?:theek|thik)\s+hai)\b",
    re.I,
)
_CLAUSE_SPLIT_RE = re.compile(r"[.!?\n;]+|\b(?:but|lekin|par|however)\b", re.I)
_ACTIVE_FAULT_RE = re.compile(
    r"\b(?:not\s+working|nahi\s+(?:chal|ho)|stopped\s+(?:working|cooling)|band\s+ho\s+gaya|"
    r"(?:problem|issue|fault)\s+(?:has\s+)?started(?:\s+again)?|"
    r"started\s+(?:failing|leaking|knocking|making)|"
    r"leaking|knocking|noise|smell|fail(?:ed|ing)?|broken|"
    r"dead|discharge|overheating|vibrating|stalling|smoking)\b",
    re.I,
)


def _resolve_issue_category(ext: LLMExtraction, prep: PreprocessedThread) -> str:
    """Clear non-fault leakage on non-repair intents; on reschedule require an unresolved active fault clause."""
    if ext.intent in ("other", "payment_query", "insurance_renewal", "cancel", "status_query"):
        return "none"
    if ext.intent == "reschedule":
        if ext.issue_category not in _FAULT_CATEGORIES:
            return "none"
        latest_turn = (prep.customer_texts[-1] if prep.customer_texts else "").strip()
        if not latest_turn:
            return "none"

        # Verify provenance: only trust why_quotes["issue"] if it belongs to the latest customer turn
        issue_quote = (ext.why_quotes.get("issue") or "").strip()
        if issue_quote:
            if _norm_ws(issue_quote) not in _norm_ws(latest_turn):
                return "none"
            if not _ACTIVE_FAULT_RE.search(issue_quote) or _RESOLVED_OR_NEGATED_RE.search(issue_quote):
                return "none"

        # Track fault state left-to-right across clauses so negated/resolved clauses override earlier ones
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(latest_turn) if c.strip()]
        active_fault = False
        for clause in clauses:
            if _HISTORICAL_FAULT_RE.search(clause) or _RESOLVED_OR_NEGATED_RE.search(clause):
                active_fault = False
            elif _ACTIVE_FAULT_RE.search(clause):
                active_fault = True
        if not active_fault:
            return "none"
        return ext.issue_category
    return ext.issue_category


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
    issue = _resolve_issue_category(ext, prep)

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
