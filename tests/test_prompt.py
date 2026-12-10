"""Prompt-integrity regression tests (static checks; does not measure live LLM accuracy)."""
from agent.prompt import SYSTEM_PROMPT


def test_prompt_distinguishes_dealer_pickup_vs_customer_driver_collection():
    low = SYSTEM_PROMPT.lower()
    # Explicit contrast for dealer-arranged pickup_drop
    assert '"pickup_drop"' in SYSTEM_PROMPT
    assert "dealership to arrange a driver" in low
    assert "send your driver" in low

    # Explicit contrast for customer-arranged collection / workshop status_query
    assert '"status_query"' in SYSTEM_PROMPT
    assert "already at the workshop" in low
    assert "own driver" in low
    assert "never decide intent from isolated words" in low
    assert '"service_booking"' in SYSTEM_PROMPT


def test_prompt_preserves_security_and_core_rules():
    assert "<untrusted_thread_data>" in SYSTEM_PROMPT
    assert "legal_threat > safety_risk > angry" in SYSTEM_PROMPT
    assert "ONLY if genuinely ambiguous" in SYSTEM_PROMPT
