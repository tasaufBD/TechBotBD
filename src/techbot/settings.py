"""Runtime configuration.

Settings that a deployer may want to change come from environment variables (or a
``.env`` file). Values that are part of the application's behaviour, such as how many
products to return, are plain constants in this module.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VALID_BACKENDS = ("auto", "groq", "ollama", "none")

# Application constants (not environment-driven).
APP_TITLE = "TechBot BD"
RETRIEVAL_TOP_K = 5  # products shown per answer
MAX_HISTORY_TURNS = 4  # earlier user/assistant turns passed to the LLM
PRICE_SLIDER_MIN = 5_000
PRICE_SLIDER_MAX = 500_000

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class ConfigError(ValueError):
    """Raised when an environment variable has an unusable value."""


@dataclass(frozen=True)
class Settings:
    llm_backend: str  # resolved: "groq", "ollama" or "none" (never "auto")
    groq_api_key: str
    groq_model: str
    ollama_model: str
    ollama_base_url: str
    llm_temperature: float
    llm_timeout_seconds: float
    embedding_model: str
    products_csv: Path
    log_level: str


def load_settings(env: Mapping[str, str]) -> Settings:
    """Build settings from a mapping. Pure function, so it is easy to test."""

    def text(name: str, default: str) -> str:
        value = env.get(name, "").strip()
        return value or default

    def number(name: str, default: float, *, minimum: float) -> float:
        raw = env.get(name, "").strip()
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError:
            raise ConfigError(f"{name} must be a number, got {raw!r}") from None
        if value < minimum:
            raise ConfigError(f"{name} must be at least {minimum}, got {value}")
        return value

    requested = text("LLM_BACKEND", "auto").lower()
    if requested not in VALID_BACKENDS:
        raise ConfigError(
            f"LLM_BACKEND must be one of {', '.join(VALID_BACKENDS)}, got {requested!r}"
        )

    api_key = text("GROQ_API_KEY", "")
    backend = requested
    if requested == "auto":
        backend = "groq" if api_key else "none"

    level = text("LOG_LEVEL", "INFO").upper()
    # getLevelName returns an int for known names and a "Level X" string otherwise.
    if not isinstance(logging.getLevelName(level), int):
        raise ConfigError(f"LOG_LEVEL is not a valid logging level: {level!r}")

    return Settings(
        llm_backend=backend,
        groq_api_key=api_key,
        groq_model=text("GROQ_MODEL", "openai/gpt-oss-120b"),
        ollama_model=text("OLLAMA_MODEL", "gemma3:4b"),
        ollama_base_url=text("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        llm_temperature=number("LLM_TEMPERATURE", 0.3, minimum=0.0),
        llm_timeout_seconds=number("LLM_TIMEOUT_SECONDS", 60.0, minimum=1.0),
        embedding_model=text("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
        products_csv=resolve_path(text("PRODUCTS_CSV", "data/processed/products.csv")),
        log_level=level,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Settings for the running process: ``.env`` first, then real environment."""
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True), override=False)
    return load_settings(os.environ)


def resolve_path(value: str | Path) -> Path:
    """Resolve a configured path against the working directory, then the project root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    from_cwd = Path.cwd() / path
    return from_cwd if from_cwd.exists() else PROJECT_ROOT / path


def configure_logging(level: str = "INFO") -> None:
    """Set up console logging once. Safe to call repeatedly (Streamlit reruns)."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep noisy third-party loggers quiet unless the user asked for debug output.
    if level.upper() != "DEBUG":
        for name in ("httpx", "httpcore", "sentence_transformers", "urllib3"):
            logging.getLogger(name).setLevel(logging.WARNING)
