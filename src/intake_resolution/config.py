"""Environment-backed configuration.

Every runtime path is configurable so tests can point at a temporary directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


DEFAULT_SENSITIVE_APPS = (
    "salesforce",
    "workday",
    "aws",
    "github",
    "okta",
    "admin_dashboard",
    "finance_reporting",
)

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_GOOGLE_API_HOSTS = {"googleapis.com", "www.googleapis.com", "generativelanguage.googleapis.com"}


def normalize_gemini_base_url(base_url: str) -> str:
    """Return Google's OpenAI-compatible API base, correcting common host-only URLs."""
    parsed = urlsplit(base_url.strip())
    if parsed.hostname not in _GOOGLE_API_HOSTS:
        return base_url.rstrip("/")
    if (
        parsed.hostname == "generativelanguage.googleapis.com"
        and parsed.path.rstrip("/") == "/v1beta/openai"
    ):
        return base_url.rstrip("/")
    return GEMINI_BASE_URL


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = "mock"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.0
    llm_timeout_s: float = 30.0
    llm_json_mode: bool = True
    max_llm_retries: int = 1

    # Policy
    confidence_threshold: float = 0.75
    sensitive_apps: tuple[str, ...] = DEFAULT_SENSITIVE_APPS

    # Paths
    data_dir: Path = Path("data")
    audit_path: Path = Path("data/audit.jsonl")
    checkpoint_path: Path = Path("data/checkpoints.sqlite")
    eval_cases_path: Path = Path("data/eval_cases.jsonl")
    review_db_path: Path = Path("data/review_queue.sqlite")
    eval_report_path: Path = Path("data/eval_report.json")

    # Cost metric (USD per 1M tokens)
    pricing_input_per_mtok: float = 0.15
    pricing_output_per_mtok: float = 0.60

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    request_max_chars: int = 4000

    # Convenience for tests and demos.
    demo_mode: bool = field(default=True)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if self.request_max_chars < 1:
            raise ValueError("request_max_chars must be positive")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ValueError("llm_temperature must be between 0 and 2")
        if self.max_llm_retries < 0:
            raise ValueError("max_llm_retries must be zero or greater")
        if self.llm_timeout_s <= 0:
            raise ValueError("llm_timeout_s must be positive")
        if self.pricing_input_per_mtok < 0 or self.pricing_output_per_mtok < 0:
            raise ValueError("token pricing must be non-negative")

    @classmethod
    def from_env(cls) -> Settings:
        if _env_bool("LANGSMITH_TRACING", False):
            os.environ.setdefault("LANGSMITH_HIDE_INPUTS", "true")
            os.environ.setdefault("LANGSMITH_HIDE_OUTPUTS", "true")
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
        is_gemini = provider in {"gemini", "google"}
        default_model = "gemini-2.5-flash" if is_gemini else "gpt-4o-mini"
        default_base = (
            "https://generativelanguage.googleapis.com/v1beta/openai"
            if is_gemini
            else "https://api.openai.com/v1"
        )
        base_url = os.getenv("LLM_BASE_URL", "").strip() or default_base
        parsed_base = urlsplit(base_url)
        if is_gemini or parsed_base.hostname in _GOOGLE_API_HOSTS:
            base_url = normalize_gemini_base_url(base_url)
        return cls(
            llm_provider=provider,
            llm_model=os.getenv("LLM_MODEL", "").strip() or default_model,
            llm_base_url=base_url.rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_temperature=_env_float("LLM_TEMPERATURE", 0.0),
            llm_timeout_s=_env_float("LLM_TIMEOUT_S", 30.0),
            llm_json_mode=_env_bool("LLM_JSON_MODE", True),
            max_llm_retries=_env_int("MAX_LLM_RETRIES", 1),
            confidence_threshold=_env_float("CONFIDENCE_THRESHOLD", 0.75),
            sensitive_apps=_env_csv("SENSITIVE_APPS", DEFAULT_SENSITIVE_APPS),
            data_dir=data_dir,
            audit_path=Path(os.getenv("AUDIT_PATH", str(data_dir / "audit.jsonl"))),
            checkpoint_path=Path(
                os.getenv("CHECKPOINT_PATH", str(data_dir / "checkpoints.sqlite"))
            ),
            eval_cases_path=Path(os.getenv("EVAL_CASES_PATH", str(data_dir / "eval_cases.jsonl"))),
            review_db_path=Path(os.getenv("REVIEW_DB_PATH", str(data_dir / "review_queue.sqlite"))),
            eval_report_path=Path(
                os.getenv("EVAL_REPORT_PATH", str(data_dir / "eval_report.json"))
            ),
            pricing_input_per_mtok=_env_float("LLM_INPUT_COST_PER_MTOK", 0.15),
            pricing_output_per_mtok=_env_float("LLM_OUTPUT_COST_PER_MTOK", 0.60),
            host=os.getenv("HOST", "0.0.0.0"),
            port=_env_int("PORT", 8000),
            request_max_chars=_env_int("REQUEST_MAX_CHARS", 4000),
            demo_mode=_env_bool("DEMO_MODE", True),
        )

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.audit_path.parent,
            self.checkpoint_path.parent,
            self.eval_cases_path.parent,
            self.review_db_path.parent,
            self.eval_report_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)
