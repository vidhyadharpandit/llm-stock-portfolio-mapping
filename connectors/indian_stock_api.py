"""
Client for the "Indian Stock Market API" (indianapi.in), used by the
Company List Agent for sector/industry-based company discovery and
company-level enrichment (financials, key metrics, recent news).

NOTE on API contract: indianapi.in's exact header name and response
shape have changed across their plan tiers historically. This client
sends the key as `X-Api-Key` (their documented convention at time of
writing) - if your account's dashboard shows a different header/auth
scheme, change AUTH_HEADER below to match. Everything else in this
module (endpoint paths, field names) follows the thesis doc's
description: /stock, /industry_search, /stockNews, /price.
"""
from __future__ import annotations

import logging

import requests

from config import CONFIG

logger = logging.getLogger(__name__)

BASE_URL = "https://stock.indianapi.in"
AUTH_HEADER = "X-Api-Key"


class IndianStockAPIError(RuntimeError):
    pass


def _headers() -> dict[str, str]:
    if not CONFIG.indian_stock_api_key:
        raise IndianStockAPIError("INDIAN_STOCK_API_KEY is not set.")
    return {AUTH_HEADER: CONFIG.indian_stock_api_key}


def _get(path: str, params: dict | None = None) -> dict:
    resp = requests.get(f"{BASE_URL}{path}", headers=_headers(), params=params or {}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def industry_search(query: str) -> list[dict]:
    """Discover companies within a sector/industry query string, e.g.
    'Solar EPC' or 'Renewable Utilities'. Returns a list of company
    payloads with fields including tickerId, companyName, mgIndustry,
    mgSector, exchangeCodeNsi, nseRic."""
    try:
        data = _get("/industry_search", {"query": query})
        return data.get("results", data if isinstance(data, list) else [])
    except Exception as e:  # noqa: BLE001
        logger.warning("industry_search('%s') failed: %s", query, e)
        return []


def get_stock(ticker_or_symbol: str) -> dict | None:
    """Full company payload: current price, technical data, financials,
    key metrics, analyst view, risk meter, shareholding, corporate
    actions, historical data, recent news."""
    try:
        return _get("/stock", {"name": ticker_or_symbol})
    except Exception as e:  # noqa: BLE001
        logger.warning("get_stock('%s') failed: %s", ticker_or_symbol, e)
        return None


def stock_news(symbol: str) -> list[dict]:
    try:
        data = _get("/stockNews", {"symbol": symbol})
        return data.get("news", data if isinstance(data, list) else [])
    except Exception as e:  # noqa: BLE001
        logger.warning("stock_news('%s') failed: %s", symbol, e)
        return []


def price(symbol: str, exchange: str = "NSE") -> dict | None:
    try:
        return _get("/price", {"symbol": symbol, "exchange": exchange})
    except Exception as e:  # noqa: BLE001
        logger.warning("price('%s') failed: %s", symbol, e)
        return None
