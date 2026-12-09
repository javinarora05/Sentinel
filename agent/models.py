"""Pydantic models for threads, tickets, and internal LLM extraction."""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


IntentType = Literal[
    "service_booking",
    "reschedule",
    "cancel",
    "pickup_drop",
    "complaint",
    "insurance_renewal",
    "payment_query",
    "status_query",
    "other",
]

IssueCategoryType = Literal[
    "periodic_service",
    "brakes",
    "ac",
    "engine",
    "electrical",
    "battery",
    "tyres",
    "body_paint",
    "noise_vibration",
    "other",
    "none",
]

UrgencyType = Literal["low", "medium", "high"]
MoodType = Literal["positive", "neutral", "frustrated", "angry"]
WindowType = Literal["morning", "afternoon", "evening"]
BookingStatusType = Literal["booked", "awaiting_customer", "not_needed"]
EscalationReasonType = Literal["angry", "legal_threat", "safety_risk", "none"]
SalesInterestType = Literal["new_car", "exchange", "accessories", "extended_warranty", "none"]


class ThreadMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128)
    channel: Literal["whatsapp", "sms"]
    sender: Literal["customer", "dealer"]
    phone: str = Field(min_length=1, max_length=64)
    ts: str = Field(min_length=1, max_length=64)
    type: Literal["text", "voice_note_transcript", "forwarded"]
    text: str = Field(max_length=4000)


class ThreadInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: str = Field(min_length=1, max_length=128)
    dealership: str = Field(min_length=1, max_length=200)
    now: str = Field(min_length=1, max_length=64)
    messages: list[ThreadMessage] = Field(min_length=1, max_length=50)


class AdvisorLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=256)


class VehicleOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: Optional[str] = None
    reg_number: Optional[str] = None


class RequestedSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    window: WindowType


class BookingOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: BookingStatusType
    slot_id: Optional[str] = None
    ticket_id: Optional[str] = None


class EscalationOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    escalate: bool
    reason: EscalationReasonType


class SalesLeadOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    is_lead: bool
    interest: SalesInterestType
    evidence: list[str] = Field(default_factory=list)


class UsageOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    llm_calls: int = Field(ge=0)
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class TicketOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: str
    customer_id: Optional[str] = None
    intent: IntentType
    vehicle: VehicleOut
    issue_category: IssueCategoryType
    urgency: UrgencyType
    mood: MoodType
    requested_slot: Optional[RequestedSlot] = None
    booking: BookingOut
    escalation: EscalationOut
    sales_lead: SalesLeadOut
    injection_detected: bool
    needs_human: bool
    usage: UsageOut


class LLMExtraction(BaseModel):
    """Structured output produced by the LLM before deterministic verification."""
    intent: IntentType
    vehicle_reg_number: Optional[str] = None
    vehicle_model: Optional[str] = None
    vehicle_ambiguous: bool = False
    issue_category: IssueCategoryType
    urgency: UrgencyType
    mood: MoodType
    requested_slot: Optional[RequestedSlot] = None
    slot_unclear_or_partial: bool = False
    escalation_escalate: bool = False
    escalation_reason: EscalationReasonType = "none"
    sales_lead_is_lead: bool = False
    sales_lead_interest: SalesInterestType = "none"
    sales_lead_evidence: list[str] = Field(default_factory=list)
    injection_detected: bool = False
    needs_human: bool = False
    ticket_summary: str = ""
    why_quotes: dict[str, str] = Field(default_factory=dict)
