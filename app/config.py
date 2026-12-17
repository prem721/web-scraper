"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for discovery, caching, rate limits, and adapters."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM settings (OpenAI-compatible)
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    # SERP Discovery
    serper_api_key: str = ""
    tavily_api_key: str = ""

    # Tier 2 Managed Social Extraction
    apify_api_token: str = ""

    # Tier 1 Official APIs
    x_bearer_token: str = ""
    instagram_access_token: str = ""

    # Cache & Storage
    cache_db_path: str = "./data/scraper_cache.sqlite3"
    cache_ttl_seconds: int = 21600  # 6 hours

    # Rate Limiting & Compliance
    rate_limit_requests_per_sec: float = 1.0
    rate_limit_burst: int = 2
    respect_robots_txt: bool = True
    request_timeout_seconds: float = 20.0
    accept_language: str = "en-US,en;q=0.9"
    user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    )

    # Tier 3 Browser
    enable_playwright: bool = False
    headless_browser: bool = True

    # Entity Resolution Thresholds
    confidence_auto_select: float = 0.85
    confidence_disambiguate: float = 0.45
    confidence_min_gap: float = 0.10

    def ensure_data_dir(self) -> Path:
        """Ensure the parent directory for the SQLite cache exists."""
        db_path = Path(self.cache_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
