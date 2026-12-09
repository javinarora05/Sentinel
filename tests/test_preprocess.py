"""Unit tests for deterministic preprocessing, reg normalization, and calendar math."""
from datetime import date

from agent.models import ThreadInput, ThreadMessage
from agent.preprocess import (
    build_calendar_table,
    extract_phones,
    extract_reg_numbers,
    norm_phone,
    norm_reg,
    preprocess_thread,
)


def _msg(id_: str, text: str, phone: str = "+919876543210", sender: str = "customer", mtype: str = "text"):
    return ThreadMessage(
        id=id_,
        channel="whatsapp",
        sender=sender,
        phone=phone,
        ts="2027-01-13T10:00:00+05:30",
        type=mtype,
        text=text,
    )


def test_reg_normalization_and_spoken_voice_note():
    assert norm_reg("ka-05 mh 1234") == "KA05MH1234"
    texts = [
        "My car is K A zero five M N eight five six five",
        "Also check MH 12 HR 2816 please",
    ]
    regs = extract_reg_numbers(texts)
    assert "KA05MN8565" in regs
    assert "MH12HR2816" in regs


def test_multi_phone_extraction():
    thread = ThreadInput(
        thread_id="T1",
        dealership="Sharma Motors",
        now="2027-01-13T10:00:00+05:30",
        messages=[
            _msg("m1", "Hi", phone="919811112222"),
            _msg("m2", "Reply", phone="+910000000000", sender="dealer"),
            _msg("m3", "Second number", phone="+91 98111-33333"),
        ],
    )
    assert norm_phone("919811112222") == "+919811112222"
    assert extract_phones(thread) == ["+919811112222", "+919811133333"]


def test_calendar_table_marks_sunday_and_out_of_range():
    cal = build_calendar_table(date(2027, 1, 15), days_ahead=25)
    assert "2027-01-15 (Fri) [TODAY / aaj]" in cal
    assert "2027-01-16 (Sat) [TOMORROW / kal]" in cal
    assert "2027-01-17 (Sun) [DAY AFTER / parso | SUNDAY CLOSED]" in cal
    assert "2027-02-07 (Sun) [SUNDAY CLOSED]" in cal
    assert "2027-02-08 (Mon) [OUT OF SLOT RANGE]" in cal


def test_preprocess_thread_smoke():
    thread = ThreadInput(
        thread_id="T2",
        dealership="Sharma Motors",
        now="2027-01-14T09:00:00+05:30",
        messages=[_msg("m1", "Need service for KA 02 RK 2335 kal morning")],
    )
    prep = preprocess_thread(thread)
    assert prep.now_date == date(2027, 1, 14)
    assert prep.reg_numbers == ["KA02RK2335"]
    assert prep.customer_phones == ["+919876543210"]
