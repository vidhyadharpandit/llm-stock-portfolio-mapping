"""
Fans out to every configured news source (Marketaux / NewsAPI / GNews),
then deduplicates the merged result the way the thesis doc describes:
different outlets syndicate the same story, so we drop near-duplicates
by comparing normalized titles, keeping one canonical copy per story
(preferring whichever provider already carries a sentiment score).
"""
from __future__ import annotations

import difflib
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import CONFIG
from connectors import news_gnews, news_marketaux, news_newsapi

logger = logging.getLogger(__name__)

_SOURCE_FNS = {
    "marketaux": news_marketaux.fetch_news,
    "newsapi": news_newsapi.fetch_news,
    "gnews": news_gnews.fetch_news,
}


def _normalize_title(title: str | None) -> str:
    return "".join(ch.lower() for ch in (title or "") if ch.isalnum() or ch.isspace()).strip()


def _is_near_duplicate(a: str, b: str, threshold: float = 0.85) -> bool:
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= threshold


def fetch_and_dedupe(company_name: str, symbol: str, lookback_days: int | None = None) -> list[dict]:
    lookback_days = lookback_days or CONFIG.news_lookback_days
    sources = CONFIG.configured_news_sources
    if not sources:
        logger.warning("No news API keys configured - returning no articles for %s.", symbol)
        return []

    raw: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(sources)) as ex:
        futures = {
            ex.submit(_SOURCE_FNS[src], company_name, symbol, lookback_days): src
            for src in sources
        }
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                raw.extend(fut.result())
            except Exception as e:  # noqa: BLE001
                logger.warning("News source '%s' raised during fetch: %s", src, e)

    # Dedup: prefer articles with a provider sentiment score already attached
    raw.sort(key=lambda a: a.get("provider_sentiment_score") is None)
    deduped: list[dict] = []
    seen_urls: set[str] = set()
    seen_titles: list[str] = []
    for art in raw:
        url = art.get("url") or ""
        title_norm = _normalize_title(art.get("title"))
        if url in seen_urls:
            continue
        if any(_is_near_duplicate(title_norm, seen) for seen in seen_titles):
            continue
        seen_urls.add(url)
        seen_titles.append(title_norm)
        deduped.append(art)

    return deduped
