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


def preprocess_thread(thread: ThreadInput) -> PreprocessedThread:
    now_date = parse_now_date(thread.now)
    customer_texts = [m.text for m in thread.messages if m.sender == "customer"]
    all_texts = [m.text for m in thread.messages]
    return PreprocessedThread(
        thread=thread,
        now_date=now_date,
        calendar_text=build_calendar_table(now_date),
        customer_phones=extract_phones(thread),
        reg_numbers=extract_reg_numbers(all_texts),
        candidate_names=extract_candidate_names(customer_texts),
        customer_texts=customer_texts,
    )
