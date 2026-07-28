"""
Best-effort client for NSE's unofficial historical-data JSON endpoint.

WARNING: this is not a documented, stable public API. NSE serves it from
the same origin as nseindia.com, gates it behind a session cookie, and
fronts it with bot-detection that changes over time. Treat this module
as a fallback/cross-check path only (per the thesis doc's "cross-source
validation" step) - yfinance (connectors/price_data.py) is the primary,
reliable path. Expect this to need maintenance (headers, cookie flow)
as NSE changes its front-end.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE = "https://www.nseindia.com"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/get-quotes/equity",
}


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    # Hitting the homepage first is required to obtain the cookies the
    # historical-data endpoint checks for.
    s.get(BASE, timeout=10)
    s.get(f"{BASE}/get-quotes/equity", timeout=10)
    return s


def _fetch_chunk(session: requests.Session, symbol: str, start: datetime, end: datetime) -> list[dict]:
    url = f"{BASE}/api/historical/cm/equity"
    params = {
        "symbol": symbol,
        "series": '["EQ"]',
        "from": start.strftime("%d-%m-%Y"),
        "to": end.strftime("%d-%m-%Y"),
    }
    resp = session.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    return payload.get("data", [])


def fetch_nse_official(symbol: str, days: int, chunk_days: int = 40) -> pd.DataFrame:
    """symbol WITHOUT exchange suffix, e.g. 'TATAPOWER'. NSE limits each
    request's date range, so we split into <=40-day chunks and concatenate,
    per the thesis doc's description of this endpoint's behaviour."""
    session = _session()
    end = datetime.utcnow()
    start_overall = end - timedelta(days=days)

    rows: list[dict] = []
    cursor = start_overall
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)
        try:
            rows.extend(_fetch_chunk(session, symbol, cursor, chunk_end))
        except Exception as e:  # noqa: BLE001
            logger.warning("NSE official chunk fetch failed for %s [%s - %s]: %s",
                            symbol, cursor.date(), chunk_end.date(), e)
        cursor = chunk_end + timedelta(days=1)

    if not rows:
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "adj_close", "volume", "source"])

    df = pd.DataFrame(rows)
    # NSE's field names for this endpoint (subject to change without notice)
    field_map = {
        "CH_TIMESTAMP": "date", "CH_OPENING_PRICE": "open", "CH_TRADE_HIGH_PRICE": "high",
        "CH_TRADE_LOW_PRICE": "low", "CH_CLOSING_PRICE": "close",
        "CH_LAST_TRADED_PRICE": "adj_close", "CH_TOT_TRADED_QTY": "volume",
    }
    df = df.rename(columns=field_map)
    for col in ["date", "open", "high", "low", "close", "adj_close", "volume"]:
        if col not in df.columns:
            df[col] = None
    df = df[["date", "open", "high", "low", "close", "adj_close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["source"] = "nse_official"
    return df.sort_values("date").drop_duplicates(subset="date")
