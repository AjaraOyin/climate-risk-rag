"""All settings come from environment variables, read in one place.

Locally I keep them in a .env file. On Vercel / Render I paste them into the
dashboard, so python-dotenv is only installed on my laptop (requirements-dev).
"""

import os
from dataclasses import dataclass
from functools import lru_cache

try:
    # Only present locally. On the server the host injects env vars directly.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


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

    rpm_limit: int  # generation requests per minute
    embed_rpm_limit: int  # embedding requests per minute
    embed_tpm_limit: int  # embedding tokens per minute (0 = no token limit)
    cache_dir: str  # empty string turns the on-disk cache off

    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str

    database_url: str


@lru_cache
def get_settings() -> Settings:
    """Build the settings once and reuse them (env vars don't change at runtime)."""
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gen_model=os.getenv("GEN_MODEL", ""),
        embed_model=os.getenv("EMBED_MODEL", ""),
        embed_dim=_int("EMBED_DIM", 0),
        # Conservative defaults so a missing value can't blow through my quota.
        rpm_limit=_int("RPM_LIMIT", 5),
        embed_rpm_limit=_int("EMBED_RPM_LIMIT", 60),
        embed_tpm_limit=_int("EMBED_TPM_LIMIT", 25000),
        cache_dir=os.getenv("CACHE_DIR", "").strip(),
        qdrant_url=os.getenv("QDRANT_URL", ""),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "climate_risk"),
        database_url=os.getenv("DATABASE_URL", "sqlite:///app.db"),
    )
