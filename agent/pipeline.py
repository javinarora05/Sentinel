"""End-to-end thread processing pipeline with per-thread idempotency and structured logging."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import ValidationError

from .config import Settings
from .llm_client import LLMClient
from .storage import CockpitStorage
from .models import (
    BookingOut,
    EscalationOut,
    LLMExtraction,
    SalesLeadOut,
    ThreadInput,
    TicketOut,
    UsageOut,
    VehicleOut,
)
from .preprocess import PreprocessedThread, infer_fallback_classification, preprocess_thread
from .prompt import SYSTEM_PROMPT, build_user_prompt
from .rules import apply_rules, build_ticket, validate_ticket_dict
from .tools_client import ToolMetrics, ToolsClient

logger = logging.getLogger("sentinel.pipeline")


@dataclass
class CockpitRecord:
    thread: dict[str, Any]
    ticket: dict[str, Any]
    summary: str
    why_quotes: dict[str, str]
    tool_calls: int
    tool_retries: int
    tool_errors: list[str]
    latency_ms: int
    model_used: str
    advisor_status: str = "pending"  # "pending" | "approved" | "handed_over"
    trace_id: str = ""
    edited_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_mentioned_vehicle: Optional[str] = None
    raw_mentioned_slot: Optional[dict[str, str]] = None
    crm_snapshot: Optional[dict[str, Any]] = None
    audit_trail: list[dict[str, Any]] = field(default_factory=list)


def _build_crm_snapshot(customer: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not customer:
        return None
    vehicles = []
    for v in customer.get("vehicles", []):
        vehicles.append(
            {
                "model": v.get("model"),
                "reg_number": v.get("reg_number"),
                "last_service_date": v.get("last_service_date"),
                "insurance_expiry": v.get("insurance_expiry"),
                "open_job": v.get("open_job"),
            }
        )
    return {
        "customer_id": customer.get("customer_id"),
        "name": customer.get("name"),
        "phones": list(customer.get("phones", [])),
        "pending_payment_inr": customer.get("pending_payment_inr", 0),
        "vehicles": vehicles,
    }


class SentinelPipeline:
    def __init__(
        self,
        settings: Settings,
        llm: LLMClient,
        tools: ToolsClient,
        storage: Optional[CockpitStorage] = None,
    ):
        self.settings = settings
        self.llm = llm
        self.tools = tools
        self.storage = storage
        self._locks: dict[str, asyncio.Lock] = {}
        self._ticket_cache: dict[str, TicketOut] = {}
        self.cockpit_records: dict[str, CockpitRecord] = {}
        self._order: list[str] = []
        self.demo_records: dict[str, CockpitRecord] = {}
        self._demo_order: list[str] = []
        self.duplicates_avoided: int = 0
        self._load_persisted_records()

    def _load_persisted_records(self) -> None:
        if not self.storage:
            return
        for raw in self.storage.list_records():
            tid = raw.get("ticket", {}).get("thread_id")
            if not tid:
                continue
            try:
                rec = CockpitRecord(
                    thread=raw["thread"],
                    ticket=raw["ticket"],
                    summary=raw.get("summary", ""),
                    why_quotes=raw.get("why_quotes", {}),
                    tool_calls=int(raw.get("tool_calls", 0)),
                    tool_retries=int(raw.get("tool_retries", 0)),
                    tool_errors=list(raw.get("tool_errors", [])),
                    latency_ms=int(raw.get("latency_ms", 0)),
                    model_used=raw.get("model_used", ""),
                    advisor_status=raw.get("advisor_status", "pending"),
                    trace_id=raw.get("trace_id", ""),
                    edited_fields=dict(raw.get("edited_fields", {})),
                    raw_mentioned_vehicle=raw.get("raw_mentioned_vehicle"),
                    raw_mentioned_slot=raw.get("raw_mentioned_slot"),
                    crm_snapshot=raw.get("crm_snapshot"),
                    audit_trail=list(raw.get("audit_trail", [])),
                )
                self.cockpit_records[tid] = rec
                if tid not in self._order:
                    self._order.append(tid)
            except (KeyError, TypeError, ValueError):
                continue

    def persist_record(self, rec: CockpitRecord) -> None:
        if not self.storage:
            return
        from dataclasses import asdict
        tid = rec.ticket["thread_id"]
        self.storage.upsert_record(tid, asdict(rec))

    def record_audit(self, thread_id: str, action: str, actor: str, details: Optional[dict[str, Any]] = None) -> None:
        rec = self.cockpit_records.get(thread_id)
        entry = {"action": action, "actor": actor, "details": details or {}, "ts": round(time.time(), 3)}
        if rec is not None:
            rec.audit_trail.append(entry)
            self.persist_record(rec)
        if self.storage:
            self.storage.append_audit(thread_id, action, actor, details)

    def list_demo_records(self) -> list[CockpitRecord]:
        return [self.demo_records[tid] for tid in reversed(self._demo_order) if tid in self.demo_records]

    def _get_lock(self, thread_id: str) -> asyncio.Lock:
        if thread_id not in self._locks:
            self._locks[thread_id] = asyncio.Lock()
        return self._locks[thread_id]

    def clear_cache(self) -> None:
        self._ticket_cache.clear()
        self.cockpit_records.clear()
        self._order.clear()
        self.duplicates_avoided = 0

    def list_records(self) -> list[CockpitRecord]:
        return [self.cockpit_records[tid] for tid in reversed(self._order) if tid in self.cockpit_records]

    async def degrade_ticket(
        self,
        thread: ThreadInput,
        *,
        prep: Optional[PreprocessedThread] = None,
        customer: Optional[dict[str, Any]] = None,
        usage: Optional[UsageOut] = None,
        tool_metrics: Optional[ToolMetrics] = None,
        deadline: Optional[float] = None,
        t0: Optional[float] = None,
        model_used: Optional[str] = None,
        trace_id: Optional[str] = None,
    ) -> TicketOut:
        """Create exactly one fallback ticket when the LLM or main path fails."""
        t0 = t0 if t0 is not None else time.perf_counter()
        trace_id = trace_id or uuid.uuid4().hex[:12]
        tool_metrics = tool_metrics or ToolMetrics()
        deadline = deadline if deadline is not None else (time.monotonic() + self.settings.tools_budget_s)
        usage = usage or UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0)
        if prep is None:
            prep = preprocess_thread(thread)

        cid = customer.get("customer_id") if customer else None
        reg = prep.reg_numbers[0] if prep.reg_numbers else None
        model = None
        if customer and len(customer.get("vehicles", [])) == 1:
            v = customer["vehicles"][0]
            model = v.get("model")
            reg = v.get("reg_number") or reg

        fb_intent, fb_issue, fb_urgency = infer_fallback_classification(prep.customer_texts)
        fb_escalate = prep.rule_escalate
        fb_reason = prep.rule_escalation_reason if fb_escalate else "none"
        fb_mood = "angry" if fb_reason == "legal_threat" else ("frustrated" if fb_reason == "safety_risk" else "neutral")

        ticket_id = None
        try:
            ticket_id, _, _ = await self.tools.create_ticket(
                thread_id=thread.thread_id,
                customer_id=cid,
                intent=fb_intent,
                slot_id=None,
                summary=f"Fallback ({fb_intent}): flagged for human review",
                escalate=fb_escalate,
                metrics=tool_metrics,
                deadline=deadline,
            )
        except Exception as exc:
            logger.error(json.dumps({"event": "degrade_create_ticket_error", "trace_id": trace_id, "error": str(exc)}))

        ticket = TicketOut(
            thread_id=thread.thread_id,
            customer_id=cid,
            intent=fb_intent,  # type: ignore[arg-type]
            vehicle=VehicleOut(model=model, reg_number=reg),
            issue_category=fb_issue,  # type: ignore[arg-type]
            urgency=fb_urgency,  # type: ignore[arg-type]
            mood=fb_mood,  # type: ignore[arg-type]
            requested_slot=None,
            booking=BookingOut(
                status="awaiting_customer" if fb_intent in ("service_booking", "reschedule", "pickup_drop") else "not_needed",
                slot_id=None,
                ticket_id=ticket_id,
            ),
            escalation=EscalationOut(escalate=fb_escalate, reason=fb_reason),  # type: ignore[arg-type]
            sales_lead=SalesLeadOut(is_lead=False, interest="none", evidence=[]),
            injection_detected=prep.rule_injection_detected,
            needs_human=True,
            usage=usage,
        )
        self._store_result(
            thread,
            ticket,
            "Fallback: flagged for human review",
            {},
            tool_metrics,
            t0,
            model_used or self.settings.llm_model,
            trace_id,
            customer=customer,
        )
        return ticket

    async def process_thread(self, thread: ThreadInput) -> TicketOut:
        lock = self._get_lock(thread.thread_id)
        async with lock:
            if thread.thread_id in self._ticket_cache:
                self.duplicates_avoided += 1
                return self._ticket_cache[thread.thread_id]

            t0 = time.perf_counter()
            trace_id = uuid.uuid4().hex[:12]
            tools_deadline = time.monotonic() + self.settings.tools_budget_s
            llm_deadline = time.monotonic() + self.settings.llm_global_budget_s
            tool_metrics = ToolMetrics()
            prep: Optional[PreprocessedThread] = None
            customer: Optional[dict[str, Any]] = None
            usage = UsageOut(llm_calls=0, prompt_tokens=0, completion_tokens=0)

            try:
                prep = preprocess_thread(thread)
                customer = await self.tools.lookup_customer(
                    prep.customer_phones,
                    prep.reg_numbers,
                    prep.candidate_names,
                    tool_metrics,
                    tools_deadline,
                )

                llm_calls = 0
                prompt_tokens = 0
                completion_tokens = 0
                model_used = self.settings.llm_model
                ext: Optional[LLMExtraction] = None

                user_prompt = build_user_prompt(prep, customer)
                try:
                    res1 = await self.llm.complete_json(SYSTEM_PROMPT, user_prompt, deadline=llm_deadline)
                    llm_calls += res1.llm_calls
                    prompt_tokens += res1.prompt_tokens
                    completion_tokens += res1.completion_tokens
                    model_used = res1.model_used

                    if res1.parsed is not None:
                        try:
                            ext = LLMExtraction.model_validate(res1.parsed)
                        except ValidationError as ve:
                            repair_prompt = (
                                f"{user_prompt}\n\nYour previous JSON failed validation:\n{ve}\n"
                                f"Previous output:\n{res1.raw_text[:800]}\nReturn ONLY valid JSON."
                            )
                            res2 = await self.llm.complete_json(
                                SYSTEM_PROMPT, repair_prompt, use_cache=False, deadline=llm_deadline
                            )
                            llm_calls += res2.llm_calls
                            prompt_tokens += res2.prompt_tokens
                            completion_tokens += res2.completion_tokens
                            if res2.parsed is not None:
                                ext = LLMExtraction.model_validate(res2.parsed)
                    else:
                        repair_prompt = (
                            f"{user_prompt}\n\nYour previous response was not valid JSON. Return ONLY valid JSON."
                        )
                        res2 = await self.llm.complete_json(
                            SYSTEM_PROMPT, repair_prompt, use_cache=False, deadline=llm_deadline
                        )
                        llm_calls += res2.llm_calls
                        prompt_tokens += res2.prompt_tokens
                        completion_tokens += res2.completion_tokens
                        if res2.parsed is not None:
                            ext = LLMExtraction.model_validate(res2.parsed)
                except Exception as exc:
                    logger.warning(
                        json.dumps({"event": "llm_fallback", "trace_id": trace_id, "thread_id": thread.thread_id, "error": str(exc)})
                    )

                usage = UsageOut(
                    llm_calls=llm_calls,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

                if ext is None:
                    return await self.degrade_ticket(
                        thread,
                        prep=prep,
                        customer=customer,
                        usage=usage,
                        tool_metrics=tool_metrics,
                        deadline=tools_deadline,
                        t0=t0,
                        model_used=model_used,
                        trace_id=trace_id,
                    )

                cid, vehicle_out, cleaned = apply_rules(ext, prep, customer)
                raw_veh_parts = [p for p in (ext.vehicle_model, ext.vehicle_reg_number) if p]
                raw_mentioned_vehicle = " ".join(raw_veh_parts) if raw_veh_parts else None
                raw_mentioned_slot = ext.requested_slot.model_dump() if ext.requested_slot else None
                needs_human = cleaned.needs_human
                summary = cleaned.ticket_summary or f"{cleaned.intent} ({cleaned.issue_category})"

                target_slot_id: Optional[str] = None
                booking_intent = cleaned.intent in ("service_booking", "reschedule", "pickup_drop")
                ambiguous_vehicle = (
                    vehicle_out.model is None
                    and vehicle_out.reg_number is None
                    and (
                        cleaned.vehicle_ambiguous
                        or bool(customer and len(customer.get("vehicles", [])) > 1)
                    )
                )
                if ambiguous_vehicle:
                    needs_human = True

                if booking_intent and cleaned.requested_slot is not None and not ambiguous_vehicle:
                    slot_res = await self.tools.check_slot(
                        cleaned.requested_slot.date,
                        cleaned.requested_slot.window,
                        tool_metrics,
                        tools_deadline,
                    )
                    if slot_res.status == "available" and slot_res.slot_id:
                        target_slot_id = slot_res.slot_id
                    elif slot_res.status == "unavailable":
                        needs_human = True

                ticket_id, booked_slot_id, outcome = await self.tools.create_ticket(
                    thread_id=thread.thread_id,
                    customer_id=cid,
                    intent=cleaned.intent,
                    slot_id=target_slot_id,
                    summary=summary,
                    escalate=cleaned.escalation_escalate,
                    metrics=tool_metrics,
                    deadline=tools_deadline,
                )

                if outcome == "failed":
                    needs_human = True

                if not booking_intent:
                    booking = BookingOut(status="not_needed", slot_id=None, ticket_id=ticket_id)
                elif booked_slot_id is not None:
                    booking = BookingOut(status="booked", slot_id=booked_slot_id, ticket_id=ticket_id)
                else:
                    booking = BookingOut(status="awaiting_customer", slot_id=None, ticket_id=ticket_id)

                cleaned = cleaned.model_copy(update={"needs_human": needs_human})
                ticket = build_ticket(
                    thread_id=thread.thread_id,
                    customer_id=cid,
                    vehicle=vehicle_out,
                    ext=cleaned,
                    booking=booking,
                    usage=usage,
                )

                errs = validate_ticket_dict(ticket.model_dump())
                if errs:
                    logger.error(json.dumps({"event": "schema_error", "trace_id": trace_id, "errors": errs}))

                self._store_result(
                    thread,
                    ticket,
                    summary,
                    cleaned.why_quotes,
                    tool_metrics,
                    t0,
                    model_used,
                    trace_id,
                    raw_mentioned_vehicle=raw_mentioned_vehicle,
                    raw_mentioned_slot=raw_mentioned_slot,
                    customer=customer,
                )
                return ticket
            except Exception as exc:
                logger.error(json.dumps({"event": "pipeline_unexpected_error", "trace_id": trace_id, "error": str(exc)}))
                return await self.degrade_ticket(
                    thread,
                    prep=prep,
                    customer=customer,
                    usage=usage,
                    tool_metrics=tool_metrics,
                    deadline=tools_deadline,
                    t0=t0,
                    trace_id=trace_id,
                )

    def _store_result(
        self,
        thread: ThreadInput,
        ticket: TicketOut,
        summary: str,
        why_quotes: dict[str, str],
        tool_metrics: ToolMetrics,
        t0: float,
        model_used: str,
        trace_id: str,
        *,
        raw_mentioned_vehicle: Optional[str] = None,
        raw_mentioned_slot: Optional[dict[str, str]] = None,
        customer: Optional[dict[str, Any]] = None,
    ) -> None:
        latency_ms = round((time.perf_counter() - t0) * 1000)
        self._ticket_cache[thread.thread_id] = ticket
        if thread.thread_id not in self.cockpit_records:
            self._order.append(thread.thread_id)
        rec = CockpitRecord(
            thread=thread.model_dump(),
            ticket=ticket.model_dump(),
            summary=summary,
            why_quotes=why_quotes,
            tool_calls=tool_metrics.calls,
            tool_retries=tool_metrics.retries,
            tool_errors=tool_metrics.errors,
            latency_ms=latency_ms,
            model_used=model_used,
            advisor_status="handed_over" if ticket.needs_human or ticket.escalation.escalate else "pending",
            trace_id=trace_id,
            raw_mentioned_vehicle=raw_mentioned_vehicle,
            raw_mentioned_slot=raw_mentioned_slot,
            crm_snapshot=_build_crm_snapshot(customer),
        )
        self.cockpit_records[thread.thread_id] = rec
        self.persist_record(rec)
        logger.info(
            json.dumps(
                {
                    "event": "thread_processed",
                    "trace_id": trace_id,
                    "thread_id": thread.thread_id,
                    "intent": ticket.intent,
                    "booking_status": ticket.booking.status,
                    "escalate": ticket.escalation.escalate,
                    "injection_detected": ticket.injection_detected,
                    "needs_human": ticket.needs_human,
                    "llm_calls": ticket.usage.llm_calls,
                    "tokens": ticket.usage.prompt_tokens + ticket.usage.completion_tokens,
                    "tool_retries": tool_metrics.retries,
                    "latency_ms": latency_ms,
                }
            )
        )
