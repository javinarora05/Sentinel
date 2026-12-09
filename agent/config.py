"""Configuration loaded from environment variables."""
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    if _ENV_PATH.exists():
        load_dotenv(_ENV_PATH, override=False)
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_fallback_model: str = "gemini-2.5-flash-lite"
    llm_api_key: str = ""
    mock_tools_url: str = "http://localhost:8081"

    # Rate limiting & budgets
    llm_rpm: int = 10
    llm_max_concurrency: int = 2
    llm_timeout_s: float = 35.0
    llm_global_budget_s: float = 100.0
    tools_budget_s: float = 45.0
    tools_per_call_timeout_s: float = 8.0

    # Public protection (payload cap on /process; rate limit only on /api/demo/*)
    demo_rpm: int = 15
    max_payload_bytes: int = 131072  # 128 KB


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash").strip(),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-flash-lite").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", os.getenv("GEMINI_API_KEY", "")).strip(),
        mock_tools_url=os.getenv("MOCK_TOOLS_URL", "http://localhost:8081").rstrip("/"),
        llm_rpm=int(os.getenv("LLM_RPM", "10")),
        llm_max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "2")),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "35.0")),
        llm_global_budget_s=float(os.getenv("LLM_GLOBAL_BUDGET_S", "100.0")),
        tools_budget_s=float(os.getenv("TOOLS_BUDGET_S", "45.0")),
        tools_per_call_timeout_s=float(os.getenv("TOOLS_PER_CALL_TIMEOUT_S", "8.0")),
        demo_rpm=int(os.getenv("DEMO_RPM", "15")),
        max_payload_bytes=int(os.getenv("MAX_PAYLOAD_BYTES", "131072")),
    )
