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
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "openai/gpt-oss-20b"
    llm_api_key: str = ""
    mock_tools_url: str = "http://localhost:8081"

    # Rate limiting & budgets (adaptive header-driven by default; LLM_RPM=0 means no fixed RPM cap)
    llm_rpm: int = 0
    llm_max_concurrency: int = 8
    llm_timeout_s: float = 35.0
    llm_global_budget_s: float = 100.0
    tools_budget_s: float = 45.0
    tools_per_call_timeout_s: float = 8.0

    # Public protection (payload cap + burst-safe TokenBucket on /process; strict limits on demo & login)
    demo_rpm: int = 15
    login_rpm: int = 5
    process_rpm: int = 120
    process_burst: int = 250
    max_payload_bytes: int = 131072  # 128 KB

    # Security, Auth, Persistence & Proxy settings
    sentinel_db_path: str = "./data/sentinel_cockpit.db"
    advisor_token: str = ""
    advisor_session_secret: str = ""
    advisor_session_ttl_s: int = 28800
    advisor_cookie_secure: bool = False
    process_api_key: str = ""
    trusted_proxies: str = ""
    allowed_origins: str = ""
    allow_live_demo: bool = False


def _parse_bool(val: str, default: bool = False) -> bool:
    if not val:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "groq").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip(),
        llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", "openai/gpt-oss-20b").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", os.getenv("GROQ_API_KEY", "")).strip(),
        mock_tools_url=os.getenv("MOCK_TOOLS_URL", "http://localhost:8081").rstrip("/"),
        llm_rpm=int(os.getenv("LLM_RPM", "0")),
        llm_max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "8")),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "35.0")),
        llm_global_budget_s=float(os.getenv("LLM_GLOBAL_BUDGET_S", "100.0")),
        tools_budget_s=float(os.getenv("TOOLS_BUDGET_S", "45.0")),
        tools_per_call_timeout_s=float(os.getenv("TOOLS_PER_CALL_TIMEOUT_S", "8.0")),
        demo_rpm=int(os.getenv("DEMO_RPM", "15")),
        login_rpm=int(os.getenv("LOGIN_RPM", "5")),
        process_rpm=int(os.getenv("PROCESS_RPM", "120")),
        process_burst=int(os.getenv("PROCESS_BURST", "250")),
        max_payload_bytes=int(os.getenv("MAX_PAYLOAD_BYTES", "131072")),
        sentinel_db_path=os.getenv("SENTINEL_DB_PATH", "./data/sentinel_cockpit.db").strip() or "./data/sentinel_cockpit.db",
        advisor_token=os.getenv("SENTINEL_ADVISOR_TOKEN", "").strip(),
        advisor_session_secret=os.getenv("SENTINEL_SESSION_SECRET", "").strip(),
        advisor_session_ttl_s=max(60, int(os.getenv("ADVISOR_SESSION_TTL_S", "28800"))),
        advisor_cookie_secure=_parse_bool(os.getenv("ADVISOR_COOKIE_SECURE", ""), default=False),
        process_api_key=os.getenv("PROCESS_API_KEY", "").strip(),
        trusted_proxies=os.getenv("TRUSTED_PROXIES", "").strip(),
        allowed_origins=os.getenv("ALLOWED_ORIGINS", "").strip(),
        allow_live_demo=_parse_bool(os.getenv("ALLOW_LIVE_DEMO", ""), default=False),
    )
