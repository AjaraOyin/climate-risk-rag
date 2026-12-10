"""All settings come from environment variables, read in one place.

Locally I keep them in a .env file. On Vercel / Render I paste them into the
dashboard, so python-dotenv is only installed on my laptop (requirements-dev).
"""

import os
import sys
from dataclasses import dataclass
from functools import lru_cache

try:
    # Only present locally. On the server the host injects env vars directly.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def utf8_console() -> None:
    """Make print() safe for "°C", "CO₂", "≥" on Windows.

    When output is piped (Git Bash, VS Code tasks), Windows Python falls back
    to the old cp1252 code page: "°" turns into a "?" box and characters like "₂"
    crash the script with UnicodeEncodeError. The command-line tools call this
    first. (The web server never prints answers, so it doesn't need it.)
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _int(name: str, default: int) -> int:
    """Read an int env var, treating a missing or empty value as the default."""
    value = os.getenv(name, "").strip()
    return int(value) if value else default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str
    gen_model: str
    embed_model: str
    embed_dim: int  # 0 means "use the model's default size"
    judge_model: str  # model that grades answers in the eval (defaults to gen_model)
    # Used by the web app only when gen_model is overloaded or out of quota.
    # Empty means no fallback.
    fallback_model: str

    rpm_limit: int  # generation requests per minute
    judge_rpm_limit: int  # requests per minute for the judge model
    embed_rpm_limit: int  # embedding requests per minute
    embed_tpm_limit: int  # embedding tokens per minute (0 = no token limit)
    cache_dir: str  # empty string turns the on-disk cache off

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str

    database_url: str

    # Protecting my free quota from strangers on the public demo.
    asks_per_ip_per_hour: int
    asks_per_day: int  # across all visitors; my generation quota is ~500 a day
    ip_hash_salt: str  # makes the stored IP hashes useless outside this app


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them (env vars don't change at runtime)."""
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gen_model=os.getenv("GEN_MODEL", ""),
        embed_model=os.getenv("EMBED_MODEL", ""),
        embed_dim=_int("EMBED_DIM", 0),
        judge_model=os.getenv("JUDGE_MODEL", "").strip() or os.getenv("GEN_MODEL", ""),
        fallback_model=os.getenv("FALLBACK_MODEL", "").strip(),
        # Conservative defaults so a missing value can't blow through my quota.
        rpm_limit=_int("RPM_LIMIT", 5),
        judge_rpm_limit=_int("JUDGE_RPM_LIMIT", 4),
        embed_rpm_limit=_int("EMBED_RPM_LIMIT", 60),
        embed_tpm_limit=_int("EMBED_TPM_LIMIT", 25000),
        cache_dir=os.getenv("CACHE_DIR", "").strip(),
        qdrant_url=os.getenv("QDRANT_URL", ""),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "climate_risk"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///app.db"),
        asks_per_ip_per_hour=_int("ASKS_PER_IP_PER_HOUR", 10),
        asks_per_day=_int("ASKS_PER_DAY", 300),
        ip_hash_salt=os.getenv("IP_HASH_SALT", "climate-risk-rag"),
    )
