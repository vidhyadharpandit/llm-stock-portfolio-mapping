"""
NewsAPI.org (https://newsapi.org) - general news aggregator, free tier
1000 req/day (~1 req/sec). Used as a secondary source: broader English
coverage of Indian and global publications, no built-in sentiment.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta

import requests

from config import CONFIG

logger = logging.getLogger(__name__)

BASE_URL = "https://newsapi.org/v2/everything"


def fetch_news(company_name: str, symbol: str, lookback_days: int = 30, limit: int = 50) -> list[dict]:
    if not CONFIG.newsapi_key:
        return []
    since = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
    params = {
        "q": company_name,
        "language": "en",
        "from": since,
        "sortBy": "publishedAt",
        "pageSize": min(limit, 100),
        "apiKey": CONFIG.newsapi_key,
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as e:  # noqa: BLE001
        logger.warning("NewsAPI fetch failed for %s: %s", company_name, e)
        return []

    articles = []
    for item in payload.get("articles", []):
        url = item.get("url", "")
        article_id = "newsapi_" + hashlib.sha1(url.encode()).hexdigest()[:16]
        articles.append({
            "article_id": article_id,
            "title": item.get("title"),
            "summary": item.get("description"),
            "url": url,
            "source": (item.get("source") or {}).get("name", "newsapi"),
            "published_at": item.get("publishedAt"),
            "provider_sentiment_score": None,
            "provider": "newsapi",
        })
    return articles
