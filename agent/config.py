"""Configuration loaded from environment variables."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip()
    llm_api_key: str = os.getenv("LLM_API_KEY", os.getenv("GEMINI_API_KEY", "")).strip()
    mock_tools_url: str = os.getenv("MOCK_TOOLS_URL", "http://localhost:8081").rstrip("/")

    # Rate limiting & budgets
    llm_rpm: int = int(os.getenv("LLM_RPM", "10"))
    llm_max_concurrency: int = int(os.getenv("LLM_MAX_CONCURRENCY", "2"))
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "35.0"))
    llm_global_budget_s: float = float(os.getenv("LLM_GLOBAL_BUDGET_S", "100.0"))
    tools_budget_s: float = float(os.getenv("TOOLS_BUDGET_S", "45.0"))
    tools_per_call_timeout_s: float = float(os.getenv("TOOLS_PER_CALL_TIMEOUT_S", "8.0"))

    # Public protection (payload cap on /process; rate limit only on /api/demo/*)
    demo_rpm: int = int(os.getenv("DEMO_RPM", "15"))
    max_payload_bytes: int = int(os.getenv("MAX_PAYLOAD_BYTES", "131072"))  # 128 KB


def get_settings() -> Settings:
    return Settings()
