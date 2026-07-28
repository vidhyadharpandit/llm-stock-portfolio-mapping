"""
Central configuration. Loads from .env (if present) and environment variables.
Nothing here talks to a network; it just resolves settings and tells you,
at import time, which optional data sources are actually usable.
"""
from __future__ import annotations

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


def _bool(env_val: str | None, default: bool) -> bool:
    if env_val is None:
        return default
    return env_val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o"))

    indian_stock_api_key: str = field(default_factory=lambda: os.getenv("INDIAN_STOCK_API_KEY", ""))
    marketaux_api_key: str = field(default_factory=lambda: os.getenv("MARKETAUX_API_KEY", ""))
    newsapi_key: str = field(default_factory=lambda: os.getenv("NEWSAPI_KEY", ""))
    gnews_api_key: str = field(default_factory=lambda: os.getenv("GNEWS_API_KEY", ""))

    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "./data")))
    price_history_days: int = field(default_factory=lambda: int(os.getenv("PRICE_HISTORY_DAYS", "730")))
    news_lookback_days: int = field(default_factory=lambda: int(os.getenv("NEWS_LOOKBACK_DAYS", "30")))
    sentiment_bias_control: bool = field(
        default_factory=lambda: _bool(os.getenv("SENTIMENT_BIAS_CONTROL"), True)
    )

    def __post_init__(self):
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "raw_cache").mkdir(exist_ok=True)
        (self.data_dir / "vector_store").mkdir(exist_ok=True)

    @property
    def configured_news_sources(self) -> list[str]:
        sources = []
        if self.marketaux_api_key:
            sources.append("marketaux")
        if self.newsapi_key:
            sources.append("newsapi")
        if self.gnews_api_key:
            sources.append("gnews")
        return sources

    def sanity_check(self) -> list[str]:
        """Returns a list of human-readable warnings. Does not raise -
        the pipeline should degrade gracefully rather than crash on a
        missing optional key."""
        warnings = []
        if not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is not set - no agent can call the LLM.")
        if not self.indian_stock_api_key:
            warnings.append(
                "INDIAN_STOCK_API_KEY is not set - Company List Agent will fall back to "
                "the theme ontology alone, with no live NSE company/sector enrichment."
            )
        if not self.configured_news_sources:
            warnings.append(
                "No news API key is set (Marketaux/NewsAPI/GNews) - the Sentiment "
                "Analysis Agent will have no articles to score."
            )
        return warnings


CONFIG = Config()

if __name__ == "__main__":
    for w in CONFIG.sanity_check():
        logging.getLogger("config").warning(w)
    print("Configured news sources:", CONFIG.configured_news_sources)
