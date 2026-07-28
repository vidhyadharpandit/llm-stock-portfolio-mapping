"""
GNews (https://gnews.io) - real-time search across Google News. Free
tier ~100 req/day. Used as a tertiary source / extra coverage check.
"""
from __future__ import annotations

import hashlib
import logging

import requests

from config import CONFIG

logger = logging.getLogger(__name__)

BASE_URL = "https://gnews.io/api/v4/search"


def fetch_news(company_name: str, symbol: str, lookback_days: int = 30, limit: int = 25) -> list[dict]:
    if not CONFIG.gnews_api_key:
        return []
    params = {
        "q": company_name,
        "lang": "en",
        "country": "in",
        "max": min(limit, 25),
        "apikey": CONFIG.gnews_api_key,
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:  # noqa: BLE001
        logger.warning("GNews fetch failed for %s: %s", company_name, e)
        return []

    articles = []
    for item in payload.get("articles", []):
        url = item.get("url", "")
        article_id = "gnews_" + hashlib.sha1(url.encode()).hexdigest()[:16]
        articles.append({
            "article_id": article_id,
            "title": item.get("title"),
            "summary": item.get("description"),
            "url": url,
            "source": (item.get("source") or {}).get("name", "gnews"),
            "published_at": item.get("publishedAt"),
            "provider_sentiment_score": None,
            "provider": "gnews",
        })
    return articles
