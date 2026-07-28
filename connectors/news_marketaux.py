"""
Marketaux (https://www.marketaux.com) - finance-focused news aggregator
with entity tagging and per-entity sentiment metadata. Free tier
available; this is the doc's preferred primary news source for India
coverage.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta

import requests

from config import CONFIG

logger = logging.getLogger(__name__)

BASE_URL = "https://api.marketaux.com/v1/news/all"


def fetch_news(company_name: str, symbol: str, lookback_days: int = 30, limit: int = 50) -> list[dict]:
    if not CONFIG.marketaux_api_key:
        return []
    since = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M")
    params = {
        "search": company_name,
        "countries": "in",
        "language": "en",
        "limit": limit,
        "published_after": since,
        "api_token": CONFIG.marketaux_api_key,
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:  # noqa: BLE001
        logger.warning("Marketaux fetch failed for %s: %s", company_name, e)
        return []

    articles = []
    for item in payload.get("data", []):
        url = item.get("url", "")
        article_id = "marketaux_" + hashlib.sha1(url.encode()).hexdigest()[:16]
        entity_sentiment = None
        for entity in item.get("entities", []):
            if symbol.split(".")[0].lower() in (entity.get("symbol", "") or "").lower():
                entity_sentiment = entity.get("sentiment_score")
                break
        articles.append({
            "article_id": article_id,
            "title": item.get("title"),
            "summary": item.get("description") or item.get("snippet"),
            "url": url,
            "source": item.get("source", "marketaux"),
            "published_at": item.get("published_at"),
            "provider_sentiment_score": entity_sentiment,
            "provider": "marketaux",
        })
    return articles
