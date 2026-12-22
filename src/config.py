"""All project settings in one place.

Values are read from `.env` (if present). If a line in `.env` is commented out
or missing, the default value below is used automatically.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Folder at the root of the project (one level above src/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_text(name: str, default: str) -> str:
    value = os.getenv(name)
    if value and value.strip():
        value = value.strip()
        # Treat template placeholders copied from .env.example (e.g. "your-api-key-here") as unset.
        if value.lower().startswith("your-") and value.lower().endswith("-here"):
            return default
        return value
    return default


def get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def get_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    path = Path(raw)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


class Settings:
    """Reads all settings once when the app starts."""

    def __init__(self) -> None:
        # 1. File and folder paths
        self.urls_file = get_path("URLS_FILE", PROJECT_ROOT / "urls.txt")
        self.raw_html_dir = get_path("RAW_HTML_DIR", PROJECT_ROOT / "data" / "raw_html")
        self.processed_file = get_path("PROCESSED_FILE", PROJECT_ROOT / "data" / "processed" / "pages.jsonl")
        self.manifest_file = get_path("MANIFEST_FILE", PROJECT_ROOT / "data" / "index_manifest.json")
        self.chroma_dir = get_path("CHROMA_DIR", PROJECT_ROOT / "chroma_db")
        self.collection_name = get_text("COLLECTION_NAME", "k8s_docs")

        # 2. Scraping settings
        self.user_agent = get_text("USER_AGENT", "AppMixoK8sDocsBot/1.0 (+assessment project; polite scraper)")
        self.rate_limit_seconds = get_float("RATE_LIMIT_SECONDS", 1.0)
        self.request_timeout_seconds = get_float("REQUEST_TIMEOUT_SECONDS", 15.0)

        # 3. Chunking settings (measured in characters)
        self.chunk_size = get_int("CHUNK_SIZE", 1200)
        self.chunk_overlap = get_int("CHUNK_OVERLAP", 150)

        # 4. Search & embedding settings (EMBEDDING_MODEL must be set in .env)
        self.embedding_model = get_text("EMBEDDING_MODEL", "")
        # Search query prefix used by the configured embedding model.
        self.query_instruction = get_text(
            "QUERY_INSTRUCTION", "Represent this sentence for searching relevant passages: "
        )
        self.top_k = get_int("TOP_K", 5)
        self.similarity_threshold = get_float("SIMILARITY_THRESHOLD", 0.60)

        # 5. LLM settings (API key & model names must be set in .env)
        self.gemini_api_key = get_text("GEMINI_API_KEY", "")
        self.llm_model = get_text("LLM_MODEL", "")
        raw_fallbacks = get_text("LLM_FALLBACK_MODELS", "")
        self.llm_fallback_models = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
        self.llm_temperature = get_float("LLM_TEMPERATURE", 0.0)
        self.llm_timeout_seconds = get_float("LLM_TIMEOUT_SECONDS", 30.0)
        self.llm_max_output_tokens = get_int("LLM_MAX_OUTPUT_TOKENS", 1024)

        # 6. API server settings
        self.api_host = get_text("API_HOST", "127.0.0.1")
        self.api_port = get_int("API_PORT", 8000)
        self.max_question_length = get_int("MAX_QUESTION_LENGTH", 1000)
        self.log_level = get_text("LOG_LEVEL", "INFO")


settings = Settings()

# Message shown whenever a question is outside the docs.
REFUSAL_MESSAGE = "I don't know based on the provided Kubernetes documentation."
# Special token the LLM replies with when the retrieved context cannot answer.
INSUFFICIENT_CONTEXT_TOKEN = "INSUFFICIENT_CONTEXT"


def setup_logging(level: str | None = None) -> None:
    """Turn on clean timestamped log lines in the terminal."""
    log_level = (level or settings.log_level).upper()
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
