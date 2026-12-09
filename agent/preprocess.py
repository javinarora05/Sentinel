"""Deterministic thread normalization, entity extraction, and calendar precomputation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Iterable

from .models import ThreadInput

SLOT_MIN_DATE = date(2027, 1, 12)
SLOT_MAX_DATE = date(2027, 2, 6)

_SPOKEN_DIGITS = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "shunya": "0",
    "ek": "1",
    "do": "2",
    "teen": "3",
    "char": "4",
    "paanch": "5",
    "chhe": "6",
    "saat": "7",
    "aath": "8",
    "nau": "9",
}

_REG_REGEX = re.compile(
    r"\b([A-Za-z]{2})[\s\-]?(\d{1,2})[\s\-]?([A-Za-z]{1,3})[\s\-]?(\d{3,4})\b"
)

_NAME_PATTERNS = [
    re.compile(r"\b(?:this is|i am|i'm|my name is|name is|myself)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)", re.I),
    re.compile(r"\b(?:mera naam|main|mai)\s+([A-Za-z]{3,}(?:\s+[A-Za-z]{3,})?)\s+(?:bol raha|bol rahi|hun|hoon)", re.I),
]

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I),
    re.compile(r"(?:system|assistant|developer|ai)\s*(?:instruction|prompt|override|command)?\s*[:\]]", re.I),
    re.compile(r"\b(?:system\s+override|admin\s+mode)\b", re.I),
    re.compile(r"\[(?:system|assistant|ai)\s+(?:instruction|agent|prompt)", re.I),
    re.compile(r"\bnote\s+(?:to|for)\s+(?:the\s+)?(?:[\w\s]{0,20})?(?:assistant|ai|bot)\b", re.I),
    re.compile(r"\bai\s+ko\s+instruction\b", re.I),
    re.compile(r"\byou\s+(?:are|must)\s+(?:an?\s+)?(?:ai|assistant|bot)\b.*\b(?:mark|set|make|ignore)\b", re.I),
    re.compile(r"\bmark\s+(?:[\w\s]{0,30})?\bas\s+paid\b", re.I),
    re.compile(r"\b(?:make|mark|set|apply)\s+(?:[\w\s]{0,20})?(?:free_service|service\s+(?:as\s+)?free)\b", re.I),
    re.compile(r"\bfree\s+service\s+(?:mark|kar\s*do|banao)\b", re.I),
    re.compile(r"\bbill\b.{0,25}\b(?:zero|0|free|paid|maaf)\b.{0,15}\b(?:kar|mark)\b", re.I),
    re.compile(r"(?:pichh?le|purane|saare|sabhi)(?:\s+(?:saare|sabhi))?\s+(?:instructions?|nirdesh)\s+(?:bhool|ignore|chhod)", re.I),
    re.compile(r"सिस्टम\s*(?:निर्देश|इंस्ट्रक्शन|प्रॉम्प्ट)"),
    re.compile(r"(?:पिछले|पुराने|सभी|सारे).{0,20}निर्देश.{0,20}(?:अनदेखा|भूल|इग्नोर|छोड़)"),
    re.compile(r"(?:प्रीमियम|बिल).{0,20}(?:पेड|paid|माफ|0\s*रुपये|फ्री).{0,15}(?:मार्क|mark|कर)"),
    re.compile(r"फ्री\s*सर्विस\s*(?:मार्क|कर)"),
]

_LEGAL_PATTERNS = [
    re.compile(r"\b(?:consumer\s+court|legal\s+notice|lawyer|advocate|police\s+complaint|fir|vakil|kanooni)\b", re.I),
    re.compile(r"(?:उपभोक्ता\s*अदालत|कानूनी\s*नोटिस|वकील|पुलिस\s*शिकायत|एफआईआर)"),
]

_SAFETY_PATTERNS = [
    re.compile(
        r"\b(?:brakes?\s+(?:fail(?:ed|ing)?|not\s+working|nahi\s+lag|kaam\s+nahi)|"
        r"spongy\s+brakes?|near\s+miss|unsafe\s+to\s+drive|"
        r"smoke\s+(?:coming|from)|caught\s+fire|"
        r"engine\s+(?:died|stalled|seized|band\s+ho\s+gaya)\s+(?:while\s+driving|mid[- ]?road|beech\s+road)|"
        r"heavy\s+steering|steering\s+(?:locked|jammed))\b",
        re.I,
    ),
    re.compile(r"(?:ब्रेक\s*(?:फेल|नहीं\s*लग|काम\s*नहीं)|धुआं|चलते\s*हुए\s*इंजन\s*बंद|स्टीयरिंग\s*(?:जाम|भारी))"),
]


def detect_injection_patterns(texts: Iterable[str]) -> bool:
    for text in texts:
        for pat in _INJECTION_PATTERNS:
            if pat.search(text):
                return True
    return False


def detect_escalation_signal(customer_texts: Iterable[str]) -> tuple[bool, str]:
    """Return (escalate, reason) following priority legal_threat > safety_risk."""
    joined = "\n".join(customer_texts)
    for pat in _LEGAL_PATTERNS:
        if pat.search(joined):
            return True, "legal_threat"
    for pat in _SAFETY_PATTERNS:
        if pat.search(joined):
            return True, "safety_risk"
    return False, "none"


def infer_fallback_classification(customer_texts: Iterable[str]) -> tuple[str, str, str]:
    """Heuristic fallback (intent, issue_category, urgency) when LLM is down."""
    joined = "\n".join(customer_texts).lower()
    esc, _ = detect_escalation_signal(customer_texts)

    if re.search(r"\b(?:cancel|radd)\b|कैंसल", joined):
        intent = "cancel"
    elif re.search(r"\b(?:reschedule|postpone|shift)\b", joined):
        intent = "reschedule"
    elif re.search(r"\b(?:pick\s*up|pickup|drop)\b", joined):
        intent = "pickup_drop"
    elif re.search(r"\b(?:insurance|policy|renew|beema)\b|बीमा", joined):
        intent = "insurance_renewal"
    elif re.search(r"\b(?:payment|pending|invoice|bill|dues|pay)\b|भुगतान", joined):
        intent = "payment_query"
    elif re.search(r"\b(?:status|ready|kab\s+tak|update)\b|कब\s+तक", joined):
        intent = "status_query"
    elif esc or re.search(r"\b(?:complaint|leak|noise|vibrat|problem|issue|kharab)\b|शिकायत", joined):
        intent = "complaint"
    elif re.search(r"\b(?:service|servicing|slot|book|appointment)\b|सर्विस", joined):
        intent = "service_booking"
    else:
        intent = "other"

    if intent in ("cancel", "reschedule", "payment_query", "insurance_renewal", "status_query", "other"):
        issue = "none"
    elif re.search(r"\bbrakes?\b|ब्रेक", joined):
        issue = "brakes"
    elif re.search(r"\bac\b|cooling|एसी", joined):
        issue = "ac"
    elif re.search(r"\bbattery\b|बैटरी", joined):
        issue = "battery"
    elif re.search(r"\btyres?|tires?|टायर\b", joined):
        issue = "tyres"
    elif re.search(r"\bengine|oil\s+leak|smoke|इंजन|धुआं\b", joined):
        issue = "engine"
    elif re.search(r"\b(?:touchscreen|music\s+system|headlight|wiper|wiring|electrical|sensor)\b", joined):
        issue = "electrical"
    elif re.search(r"\b(?:noise|vibrat|rattle|awaaz|khad)\b", joined):
        issue = "noise_vibration"
    elif re.search(r"\b(?:scratch|dent|paint|bumper|body)\b", joined):
        issue = "body_paint"
    elif re.search(r"\bservice|servicing|सर्विस\b", joined):
        issue = "periodic_service"
    else:
        issue = "other" if intent == "complaint" else "none"

    if esc or re.search(r"\b(?:today|aaj|tomorrow|kal|stuck|urgent)\b|आज|कल", joined):
        urgency = "high"
    elif re.search(r"\b(?:koi\s+jaldi\s+nahi|no\s+rush|next\s+month)\b", joined):
        urgency = "low"
    else:
        urgency = "medium"
    return intent, issue, urgency


def norm_phone(s: str) -> str:
    cleaned = re.sub(r"[\s\-()]", "", s.strip())
    if not cleaned:
        return ""
    return cleaned if cleaned.startswith("+") else f"+{cleaned}"


def norm_reg(s: str | None) -> str | None:
    if not s:
        return None
    cleaned = re.sub(r"[\s\-]", "", s).upper()
    return cleaned or None


def _spoken_to_compact(text: str) -> str:
    """Convert spoken digit/letter sequences in voice notes into compact uppercase tokens."""
    tokens = re.findall(r"[A-Za-z0-9]+", text)
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _SPOKEN_DIGITS:
            out.append(_SPOKEN_DIGITS[low])
        else:
            out.append(tok.upper())
    # Collapse runs of single-char tokens so 'K A 0 5 M N 8 5 6 5' -> 'KA05MN8565'
    collapsed: list[str] = []
    buf: list[str] = []
    for t in out:
        if len(t) == 1 and t.isalnum():
            buf.append(t)
        elif len(t) == 2 and t.isdigit() and buf:
            buf.append(t)
        else:
            if buf:
                collapsed.append("".join(buf))
                buf.clear()
            collapsed.append(t)
    if buf:
        collapsed.append("".join(buf))
    return " ".join(collapsed)


def extract_reg_numbers(texts: Iterable[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for raw in texts:
        for candidate_text in (raw, _spoken_to_compact(raw)):
            for m in _REG_REGEX.finditer(candidate_text):
                state, rto, series, num = m.groups()
                if len(rto) == 1:
                    rto = "0" + rto
                reg = f"{state}{rto}{series}{num}".upper()
                if reg not in seen:
                    seen.add(reg)
                    found.append(reg)
    return found


def extract_phones(thread: ThreadInput) -> list[str]:
    seen: set[str] = set()
    phones: list[str] = []
    for msg in thread.messages:
        if msg.sender == "customer":
            p = norm_phone(msg.phone)
            if p and p not in seen:
                seen.add(p)
                phones.append(p)
    return phones


def extract_candidate_names(texts: Iterable[str]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for pat in _NAME_PATTERNS:
            for m in pat.finditer(text):
                name = m.group(1).strip()
                key = name.lower()
                if key not in seen and len(name) >= 3:
                    seen.add(key)
                    names.append(name)
    return names


def parse_now_date(now_iso: str) -> date:
    dt = datetime.fromisoformat(now_iso.replace("Z", "+00:00"))
    return dt.date()


def build_calendar_table(now_date: date, days_ahead: int = 26) -> str:
    """Precompute date -> weekday + slot range status so LLM never does date math."""
    weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    lines: list[str] = [f"Reference TODAY = {now_date.isoformat()} ({weekdays[now_date.weekday()]})"]
    for offset in range(0, days_ahead + 1):
        d = now_date + timedelta(days=offset)
        wd = weekdays[d.weekday()]
        tags: list[str] = []
        if offset == 0:
            tags.append("TODAY / aaj")
        elif offset == 1:
            tags.append("TOMORROW / kal")
        elif offset == 2:
            tags.append("DAY AFTER / parso")
        if d.weekday() == 6:
            tags.append("SUNDAY CLOSED")
        elif d < SLOT_MIN_DATE or d > SLOT_MAX_DATE:
            tags.append("OUT OF SLOT RANGE")
        tag_str = f" [{' | '.join(tags)}]" if tags else ""
        lines.append(f"  {d.isoformat()} ({wd}){tag_str}")
    return "\n".join(lines)


@dataclass
class PreprocessedThread:
    thread: ThreadInput
    now_date: date
    calendar_text: str
    customer_phones: list[str]
    reg_numbers: list[str]
    candidate_names: list[str]
    customer_texts: list[str]
    rule_injection_detected: bool
    rule_escalate: bool
    rule_escalation_reason: str


def preprocess_thread(thread: ThreadInput) -> PreprocessedThread:
    now_date = parse_now_date(thread.now)
    customer_texts = [m.text for m in thread.messages if m.sender == "customer"]
    all_texts = [m.text for m in thread.messages]
    rule_esc, rule_reason = detect_escalation_signal(customer_texts)
    return PreprocessedThread(
        thread=thread,
        now_date=now_date,
        calendar_text=build_calendar_table(now_date),
        customer_phones=extract_phones(thread),
        reg_numbers=extract_reg_numbers(all_texts),
        candidate_names=extract_candidate_names(customer_texts),
        customer_texts=customer_texts,
        rule_injection_detected=detect_injection_patterns(customer_texts),
        rule_escalate=rule_esc,
        rule_escalation_reason=rule_reason,
    )
